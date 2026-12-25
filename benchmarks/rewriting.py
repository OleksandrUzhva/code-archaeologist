"""Measure what the search queries written by a model add to the search.

Usage: uv run --env-file .env python benchmarks/rewriting.py path/to/flask [claude|local] [--best]

--best also measures the results sorted by the reranker, which has to be running.
"""

import sys

from code_quality import find_lines
from common import REPO
from word_search import find_place, load

from archaeologist.git_history import read_files
from archaeologist.rewrite import rewrite
from archaeologist.search import search, search_code

FOUND = 50


def compare_history(model: str, ways: list[str]) -> None:
    questions = load("search_questions.json")
    rewritten = [rewrite(question["russian"], model, REPO) for question in questions]
    for way in ways:
        for name, all_queries in [("question", [[]] * len(questions)), ("+ queries", rewritten)]:
            places = []
            for question, queries in zip(questions, all_queries, strict=True):
                found = search(question["russian"], None, way, FOUND, queries, REPO)
                places.append(
                    find_place(
                        [
                            any(answer in (r.id, r.id[:8]) for answer in question["answers"])
                            for r in found
                        ]
                    )
                )
            show("history", way, name, places)


def compare_code(repo: str, model: str, ways: list[str]) -> None:
    sources = dict(read_files(repo, ".py"))
    questions = load("code_questions.json")
    rewritten = [rewrite(question["russian"], model, REPO) for question in questions]
    for way in ways:
        for name, all_queries in [("question", [[]] * len(questions)), ("+ queries", rewritten)]:
            places = []
            for question, queries in zip(questions, all_queries, strict=True):
                path = question["path"]
                targets = [find_lines(sources[path], one) for one in question["functions"]]
                found = search_code(question["russian"], way, FOUND, queries, REPO)
                places.append(
                    find_place(
                        [
                            r.path == path
                            and any(r.start_line <= a and r.end_line >= b for a, b in targets)
                            for r in found
                        ]
                    )
                )
            show("code", way, name, places)


def show(what: str, way: str, name: str, places: list) -> None:
    counts = [sum(p is not None and p <= top for p in places) for top in (5, 10, FOUND)]
    print(f"{what}, {way}, {name}: {counts} in the first 5, 10, {FOUND}, {places}", flush=True)


if __name__ == "__main__":
    model = "local" if "local" in sys.argv else "claude"
    ways = ["both", "best"] if "--best" in sys.argv else ["both"]
    compare_history(model, ways)
    compare_code(sys.argv[1], model, ways)
