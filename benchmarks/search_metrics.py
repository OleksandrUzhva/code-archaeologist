"""Measure how often the search of the ask command finds the expected source, and where.

Usage: uv run --env-file .env python benchmarks/search_metrics.py [claude|local]

The queries of the model are kept in a file, so only the first run asks it. They are written again
when the question, the model or the prompt changes.
"""

import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import FLASK, Project
from word_search import find_place, load

from archaeologist import db
from archaeologist.context import (
    MAX_FOUND,
    MAX_HISTORY_CHARS,
    MAX_RECORDS,
    WAY,
    describe_history,
    fit,
    remove_repeats,
)
from archaeologist.metrics import get_mrr, get_recall
from archaeologist.rewrite import PROMPT_FILE, rewrite
from archaeologist.search import CANDIDATES, Result, join_lists, search

CACHE_FILE = Path(__file__).parent / ".cache" / "queries.json"
WORKERS = 4


def rewrite_all(questions: list[str], model: str, repo: str) -> list[list[str]]:
    """Return the queries for every question, ask the model only for the missing ones."""
    cache = json.loads(CACHE_FILE.read_text(encoding="utf-8")) if CACHE_FILE.exists() else {}
    prompt = PROMPT_FILE.read_text(encoding="utf-8")
    keys = [
        hashlib.sha256(f"{model}\n{prompt}\n{repo}\n{q}".encode()).hexdigest() for q in questions
    ]
    missing = [(key, q) for key, q in zip(keys, questions, strict=True) if key not in cache]
    print(f"{len(missing)} questions for the model, {len(keys) - len(missing)} from the file")
    CACHE_FILE.parent.mkdir(exist_ok=True)
    with ThreadPoolExecutor(WORKERS) as pool:
        answers = pool.map(lambda item: rewrite(item[1], model, repo), missing)
        for (key, _), queries in zip(missing, answers, strict=True):
            cache[key] = queries
            # Saved after every answer: an error must not waste the previous ones.
            CACHE_FILE.write_text(json.dumps(cache, ensure_ascii=False, indent=1), encoding="utf-8")
    return [cache[key] for key in keys]


def is_right(record: Result, sources: list[str]) -> bool:
    return record.id in sources or (record.kind == "commit" and record.id[:8] in sources)


def find(question: str, queries: list[str], repo: str, way: str) -> list[Result]:
    """Search in one way for the question and for the queries.

    search uses the queries only to join both ways. A single way gets them here, otherwise the
    comparison would show what the queries give and not what the way gives.
    """
    if way in ("both", "best"):
        return search(question, way=way, limit=MAX_FOUND, queries=queries, repo=repo)
    lists = [search(text, way=way, limit=CANDIDATES, repo=repo) for text in [question, *queries]]
    return join_lists(lists, lambda record: (record.kind, record.id))[:MAX_FOUND]


def measure(
    question: dict, queries: list[str], repo: str, way: str = WAY
) -> tuple[int | None, bool]:
    """Return the place of the first right record and whether the model gets to read it."""
    found = find(question["russian"], queries, repo, way)
    with db.connect() as conn:
        records = remove_repeats(conn, found)
        place = find_place([is_right(record, question["sources"]) for record in records])
        texts = fit(describe_history(conn, records[:MAX_RECORDS]), MAX_HISTORY_CHARS)
    urls = {text.url for text in texts}
    return place, place is not None and records[place - 1].url in urls


def measure_all(model: str, project: Project, way: str = WAY) -> list[tuple[int | None, bool]]:
    """Measure all the questions that have an answer, with the queries of the model."""
    questions = [question for question in load(project.questions) if question["sources"]]
    rewritten = rewrite_all([question["russian"] for question in questions], model, project.repo)
    return [
        measure(q, queries, project.repo, way)
        for q, queries in zip(questions, rewritten, strict=True)
    ]


def show(name: str, results: list[tuple[int | None, bool]]) -> None:
    places = [place for place, _ in results]
    read = sum(was_read for _, was_read in results)
    print(
        f"{name:28} recall@10 {get_recall(places, 10):.2f}  recall@8 {get_recall(places, 8):.2f}  "
        f"MRR {get_mrr(places):.2f}  read by the model {read} of {len(results)}  {places}"
    )


if __name__ == "__main__":
    model = "local" if "local" in sys.argv else "claude"
    # There is nothing to find for the questions without an answer.
    questions = [q for q in load(FLASK.questions) if q["sources"]]
    rewritten = rewrite_all([q["russian"] for q in questions], model, FLASK.repo)
    for name, all_queries in [("question", [[]] * len(questions)), ("+ queries", rewritten)]:
        results = [
            measure(q, queries, FLASK.repo)
            for q, queries in zip(questions, all_queries, strict=True)
        ]
        for kind in ("names", "plain"):
            chosen = [r for q, r in zip(questions, results, strict=True) if q["kind"] == kind]
            show(f"{name}, {kind}", chosen)
        show(f"{name}, all", results)
    for number, (question, queries) in enumerate(zip(questions, rewritten, strict=True), start=1):
        print(f"{number}. {question['russian']}\n   {queries}")
