"""Check whether the neighbours in the graph of links help the ask command.

Usage: uv run --env-file .env python benchmarks/graph_expansion.py [--rerank]

The search finds the records, then everything linked to the best of them is added.
With --rerank it needs the running reranker and takes about 6 minutes. The queries of Claude come
from the file of search_metrics.py.
"""

import sys
import time
from collections.abc import Iterable
from concurrent.futures import ThreadPoolExecutor

import psycopg
from common import PROJECTS
from search_metrics import WORKERS, rewrite_all
from word_search import load

from archaeologist import db, rerank
from archaeologist.context import (
    MAX_FOUND,
    MAX_HISTORY_CHARS,
    MAX_ISSUE_CHARS,
    MAX_RECORDS,
    WAY,
    Source,
    describe_history,
    fit,
    remove_repeats,
)
from archaeologist.search import MERGE_MESSAGE, Result, search

# All records one step away, in both directions. The commits of a found pull request are left out:
# they repeat it. Issues are not in the search, so the links are the only way to them.
FIND_NEIGHBOURS = """
    WITH known AS (SELECT id FROM repositories WHERE name = %(repo)s),
    edges AS (
        SELECT l.source_kind AS from_kind, l.source_id AS from_id,
               CASE WHEN p.number IS NULL THEN 'issue' ELSE 'pull_request' END AS to_kind,
               l.target_number::text AS to_id, l.kind AS link
        FROM links l
        LEFT JOIN pull_requests p ON p.repo_id = l.repo_id AND p.number = l.target_number
        WHERE l.repo_id = (SELECT id FROM known)
    ),
    near AS (
        SELECT to_kind AS kind, to_id AS id FROM edges
        WHERE from_kind = %(kind)s AND from_id = %(id)s
        UNION
        SELECT from_kind, from_id FROM edges
        WHERE to_kind = %(kind)s AND to_id = %(id)s AND link <> 'part_of'
    )
    SELECT 'commit', %(repo)s, c.sha, c.authored_at, c.message, 0
    FROM near JOIN commits c ON near.kind = 'commit' AND c.sha = near.id
    WHERE c.repo_id = (SELECT id FROM known) AND NOT c.message ~ %(merge)s
    UNION ALL
    SELECT 'pull request', %(repo)s, near.id, p.created_at, concat_ws(E'\\n\\n', p.title, p.body), 0
    FROM near JOIN pull_requests p ON near.kind = 'pull_request' AND p.number::text = near.id
    WHERE p.repo_id = (SELECT id FROM known)
    UNION ALL
    SELECT 'issue', %(repo)s, near.id, i.created_at, concat_ws(E'\\n\\n', i.title, i.body), 0
    FROM near JOIN issues i ON near.kind = 'issue' AND i.number::text = near.id
    WHERE i.repo_id = (SELECT id FROM known)
"""


def get_key(record: Result) -> tuple[str, str]:
    return record.kind, record.id


def find_neighbours(conn: psycopg.Connection, record: Result) -> list[Result]:
    kind = record.kind.replace(" ", "_")
    values = {"repo": record.repository, "kind": kind, "id": record.id, "merge": MERGE_MESSAGE}
    return [Result(*row) for row in conn.execute(FIND_NEIGHBOURS, values)]


def describe(conn: psycopg.Connection, records: Iterable[Result]) -> list[Source]:
    """Do the same as the ask command, but let an issue be a record of its own."""
    sources: dict[str, Source] = {}
    for record in records:
        if record.kind == "issue":
            text = f"[issue {record.id}]\n{record.text.strip()[:MAX_ISSUE_CHARS]}"
            described = [Source(f"issue {record.id}", record.title, "", text)]
        else:
            described = describe_history(conn, [record])
        for source in described:
            sources.setdefault(source.label, source)
    return fit(list(sources.values()), MAX_HISTORY_CHARS)


def prepare(question: dict, queries: list[str], repo: str) -> dict:
    """Do everything that does not need the reranker."""
    found = search(question["russian"], way=WAY, limit=MAX_FOUND, queries=queries, repo=repo)
    with db.connect() as conn:
        records = remove_repeats(conn, found)
        near = {get_key(r): find_neighbours(conn, r) for r in records[:MAX_RECORDS]}
        issues = [
            number
            for (number,) in conn.execute(
                "SELECT i.number::text FROM issues i JOIN repositories r ON r.id = i.repo_id"
                " WHERE r.name = %s AND i.number::text = ANY(%s)",
                [repo, question["sources"]],
            )
        ]
    return {"question": question, "query": queries[0], "records": records, "near": near} | {
        "issues": issues
    }


def order(prepared: dict, with_reranker: bool) -> dict[str, list[Result]]:
    """Return the records of every way, the best ones first."""
    records, near = prepared["records"], prepared["near"]
    inserted = {}
    for record in records:
        for one in [record, *near.get(get_key(record), [])]:
            inserted.setdefault(get_key(one), one)
    pool = {get_key(record): record for record in records} | inserted
    ways = {"now": records, "graph, no reranker": list(inserted.values())}
    if not with_reranker:
        return ways
    texts = [record.text for record in pool.values()]
    for name, text in (
        ("question", prepared["question"]["russian"]),
        ("query", prepared["query"]),
    ):
        # The score of a text does not depend on the other texts, so one request serves two ways.
        scores = dict(zip(pool, rerank.score(text, texts), strict=True))
        ways[f"reranker ({name})"] = sorted(records, key=lambda r: -scores[get_key(r)])
        ways[f"graph + reranker ({name})"] = sorted(
            pool.values(), key=lambda r: -scores[get_key(r)]
        )
    return ways


def is_expected(source: Source, sources: list[str]) -> bool:
    kind, _, id_ = source.label.partition(" ")
    return kind in ("PR", "issue", "commit") and id_ in sources


if __name__ == "__main__":
    started = time.monotonic()
    prepared = []
    for project in PROJECTS.values():
        questions = [q for q in load(project.questions) if q["sources"]]
        rewritten = rewrite_all([q["russian"] for q in questions], "claude", project.repo)
        with ThreadPoolExecutor(WORKERS) as pool:
            jobs = [
                pool.submit(prepare, q, queries, project.repo)
                for q, queries in zip(questions, rewritten, strict=True)
            ]
            prepared += [job.result() for job in jobs]
    print(f"Search: {time.monotonic() - started:.0f} s", flush=True)

    started = time.monotonic()
    with_reranker = "--rerank" in sys.argv
    orders = [order(one, with_reranker) for one in prepared]
    print(f"Reranker: {time.monotonic() - started:.0f} s")
    with_issue = sum(bool(one["issues"]) for one in prepared)
    added = sum(len({get_key(n) for near in p["near"].values() for n in near}) for p in prepared)
    print(f"Neighbours per question: {added / len(prepared):.1f}")

    reads: dict[str, list[bool]] = {}
    labels: dict[str, list[list[str]]] = {}
    print(f"\n{'':30} right source   right issue   texts   won and lost against now")
    for way in orders[0]:
        reads[way], labels[way], issues, count = [], [], 0, 0
        for one, ways in zip(prepared, orders, strict=True):
            with db.connect() as conn:
                shown = describe(conn, ways[way][:MAX_RECORDS])
            reads[way].append(any(is_expected(s, one["question"]["sources"]) for s in shown))
            issues += any(is_expected(s, one["issues"]) for s in shown)
            count += len(shown)
            labels[way].append([source.label for source in shown])
        pairs = list(zip(reads[way], reads["now"], strict=True))
        print(
            f"{way:30} {sum(reads[way]):5} of {len(prepared)}   {issues:5} of {with_issue}"
            f"   {count / len(prepared):5.1f}   +{pairs.count((True, False))}"
            f" -{pairs.count((False, True))}"
        )

    for number, one in enumerate(prepared):
        for way in list(orders[0])[1:]:
            if reads[way][number] != reads["now"][number]:
                print(f"\n{one['question']['russian']}\n  expected {one['question']['sources']}")
                print(f"  now: {labels['now'][number]}\n  {way}: {labels[way][number]}")
