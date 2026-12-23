"""Compare the search by meaning with the search by words.

Usage: uv run --env-file .env python benchmarks/word_search.py path/to/flask
"""

import json
import sys
from pathlib import Path

from code_quality import find_lines

from archaeologist import db
from archaeologist.git_history import read_files
from archaeologist.search import MERGE_MESSAGE, search, search_code

FOLDER = Path(__file__).parent

# Settings and functions of Flask, from very rare to rather common ones.
NAMES = [
    "SESSION_REFRESH_EACH_REQUEST",
    "TRAP_BAD_REQUEST_ERRORS",
    "_got_first_request",
    "PROPAGATE_EXCEPTIONS",
    "stream_with_context",
    "json_available",
    "EXPLAIN_TEMPLATE_LOADING",
    "MAX_FORM_MEMORY_SIZE",
    "_AppCtxGlobals",
    "send_file_max_age_default",
    "should_ignore_error",
    "copy_current_request_context",
]

COUNT_RECORDS = """
    SELECT (SELECT count(*) FROM commits
            WHERE strpos(message, %(name)s) > 0 AND NOT message ~ %(merge)s)
         + (SELECT count(*) FROM pull_requests
            WHERE strpos(concat_ws(' ', title, body), %(name)s) > 0)
"""


def load(name: str) -> list[dict]:
    return json.loads((FOLDER / name).read_text(encoding="utf-8"))


def compare_names() -> None:
    print("Records with the name in the first 10: meaning, words, possible")
    totals = [0, 0, 0]
    with db.connect() as conn:
        for name in NAMES:
            [count] = conn.execute(COUNT_RECORDS, {"name": name, "merge": MERGE_MESSAGE}).fetchone()
            row = [
                sum(name in result.text for result in search(f"Why was {name} changed?", None, way))
                for way in (False, True)
            ]
            row.append(min(count, 10))
            totals = [total + value for total, value in zip(totals, row, strict=True)]
            print(f"  {name}: {row}")
    print(f"  total: {totals}")


def find_place(found: list[bool]) -> int | None:
    return found.index(True) + 1 if True in found else None


def compare_history() -> None:
    questions = load("search_questions.json")
    for language in ("russian", "english"):
        for by_words in (False, True):
            places = [
                find_place(
                    [
                        any(r.id == answer or r.id[:8] == answer for answer in question["answers"])
                        for r in search(question[language], None, by_words)
                    ]
                )
                for question in questions
            ]
            show("history", language, by_words, places, 10)


def compare_code(repo: str) -> None:
    sources = dict(read_files(repo, ".py"))
    questions = load("code_questions.json")
    for language in ("russian", "english"):
        for by_words in (False, True):
            places = []
            for question in questions:
                path = question["path"]
                targets = [find_lines(sources[path], name) for name in question["functions"]]
                places.append(
                    find_place(
                        [
                            r.path == path
                            and any(r.start_line <= a and r.end_line >= b for a, b in targets)
                            for r in search_code(question[language], by_words)
                        ]
                    )
                )
            show("code", language, by_words, places, 5)


def show(what: str, language: str, by_words: bool, places: list, top: int) -> None:
    way = "words" if by_words else "meaning"
    found = sum(place is not None and place <= top for place in places)
    print(f"{what}, {language}, {way}: {found} of {len(places)} in the first {top}, {places}")


if __name__ == "__main__":
    compare_names()
    compare_history()
    compare_code(sys.argv[1])
