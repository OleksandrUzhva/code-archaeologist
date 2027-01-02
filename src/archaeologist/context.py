"""Collect the texts that the model reads before it answers a question."""

from collections.abc import Iterable
from dataclasses import dataclass
from datetime import datetime

import psycopg

from archaeologist import db
from archaeologist.search import CodeResult, Result, search, search_code
from archaeologist.tracing import trace

# More records are found than needed, because some of them repeat each other.
MAX_FOUND = 20
MAX_RECORDS = 8
MAX_CODE = 2

# The model sees 4096 tokens at once, together with the rules and its answer.
# Longer input would be cut without a warning, so the texts are limited here.
MAX_HISTORY_CHARS = 6500
MAX_CODE_CHARS = 2500
MAX_RECORD_CHARS = 1500
MAX_ISSUE_CHARS = 1000

FIND_OWN_PULL_REQUESTS = """
    SELECT l.target_number::text FROM links l JOIN repositories r ON r.id = l.repo_id
    WHERE r.name = %s AND l.source_kind = 'commit' AND l.source_id = %s AND l.kind = 'part_of'
"""
FIND_STATE = """
    SELECT p.state, p.merged_at FROM pull_requests p JOIN repositories r ON r.id = p.repo_id
    WHERE r.name = %s AND p.number = %s
"""
FIND_CLOSED_ISSUES = """
    SELECT i.number, i.title, coalesce(i.body, '')
    FROM links l
    JOIN repositories r ON r.id = l.repo_id
    JOIN issues i ON i.repo_id = l.repo_id AND i.number = l.target_number
    WHERE r.name = %s AND l.source_kind = %s AND l.source_id = %s AND l.kind = 'closes'
    ORDER BY i.number
"""


@dataclass
class Source:
    """One text for the model with the name that an answer can refer to."""

    label: str
    title: str
    url: str
    text: str
    # Nobody has accepted this text: an issue or a pull request that was not merged.
    from_anybody: bool = False


# The queries already put the right records first. The reranker made the order worse, because it
# compares English records with the question, which can be in another language.
WAY = "both"


def collect(question: str, queries: Iterable[str] = (), repo: str | None = None) -> list[Source]:
    """Find the history and the code for the question, the most useful texts first.

    The queries are the same question in other words.
    """
    queries = list(queries)
    with trace("search", "retriever", input={"question": question, "queries": queries}) as note:
        found = search(question, way=WAY, limit=MAX_FOUND, queries=queries, repo=repo)
        pieces = search_code(question, way=WAY, limit=MAX_CODE, queries=queries, repo=repo)
        code = [describe_code(piece) for piece in pieces]
        with db.connect() as conn:
            records = remove_repeats(conn, found)
            history = describe_history(conn, records[:MAX_RECORDS])
        sources = fit(history, MAX_HISTORY_CHARS) + fit(code, MAX_CODE_CHARS)
        # The rest shows whether the right record was found, but too low for the model to see it.
        note(
            output=[f"{source.label}: {source.title}" for source in sources],
            metadata={"found": [f"{one.kind} {one.id[:8]}: {one.title}" for one in records]},
        )
    return sources


def remove_repeats(conn: psycopg.Connection, found: list[Result]) -> list[Result]:
    """Keep only the pull request if its commits are found as well: it usually says more.

    The pull request takes the best place among them.
    """
    pull_requests = {(r.repository, r.id): r for r in found if r.kind == "pull request"}
    kept = {}
    for record in found:
        if record.kind == "commit":
            for (number,) in conn.execute(FIND_OWN_PULL_REQUESTS, [record.repository, record.id]):
                record = pull_requests.get((record.repository, number), record)
        # A dictionary keeps the order in which the keys were added first.
        kept.setdefault((record.repository, record.kind, record.id), record)
    return list(kept.values())


def describe_history(conn: psycopg.Connection, records: list[Result]) -> list[Source]:
    """Add the state to every record and put the issues that it closes after it."""
    sources = []
    used_issues = set()
    for record in records:
        text = record.text.strip()[:MAX_RECORD_CHARS]
        if record.kind == "commit":
            label = f"commit {record.id[:8]}"
            state, merged = f"{record.date:%Y-%m-%d}", True
        else:
            label = f"PR {record.id}"
            state, merged = describe_state(conn, record)
        text = f"[{label}] {state}\n{text}"
        sources.append(Source(label, record.title, record.url, text, from_anybody=not merged))

        kind = record.kind.replace(" ", "_")
        issues = conn.execute(FIND_CLOSED_ISSUES, [record.repository, kind, record.id])
        for number, title, body in issues:
            # The same issue can belong to several records, once is enough.
            if (record.repository, number) in used_issues:
                continue
            used_issues.add((record.repository, number))
            text = f"[issue {number}] solved by {label}\n{title}\n{body.strip()[:MAX_ISSUE_CHARS]}"
            url = f"https://github.com/{record.repository}/issues/{number}"
            sources.append(Source(f"issue {number}", title, url, text, from_anybody=True))
    return sources


def describe_state(conn: psycopg.Connection, record: Result) -> tuple[str, bool]:
    """Return the state of the pull request in words and whether it was accepted."""
    state, merged_at = conn.execute(FIND_STATE, [record.repository, int(record.id)]).fetchone()
    return format_state(state, record.date, merged_at), merged_at is not None


def format_state(state: str, created_at: datetime, merged_at: datetime | None) -> str:
    """Say whether the pull request was accepted and when."""
    if merged_at:
        return f"merged {merged_at:%Y-%m-%d}"
    if state == "open":
        return f"opened {created_at:%Y-%m-%d}, not merged yet"
    return f"opened {created_at:%Y-%m-%d}, closed without merging"


def describe_code(code: CodeResult) -> Source:
    label = f"code {code.path}:{code.start_line}-{code.end_line}"
    title = code.signature or "code outside functions"
    text = f"[{label}] current code\n{title}\n{code.content[:MAX_RECORD_CHARS]}"
    return Source(label, title, code.url, text)


def fit(sources: list[Source], limit: int) -> list[Source]:
    """Take the first sources that fit into the limit. A long one gives way to shorter ones."""
    taken = []
    for source in sources:
        if len(source.text) <= limit:
            taken.append(source)
            limit -= len(source.text)
    return taken
