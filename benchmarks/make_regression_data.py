"""Save a small part of the history of Flask for the regression test of the search.

Usage: uv run --env-file .env python benchmarks/make_regression_data.py

The test runs where there is no Ollama, no Claude and no history of Flask, so the file has the
questions, the queries of Claude, all the embeddings and the records that compete for the first
places. Run it again only when the questions or the model for embeddings change.
"""

import base64
import json
import re
from pathlib import Path

import numpy as np
from common import FLASK
from search_metrics import rewrite_all
from word_search import load

from archaeologist import db
from archaeologist.embed import QUESTION_TASK, embed_question
from archaeologist.search import search

FILE = Path(__file__).parent.parent / "tests" / "data" / "search_regression.json"
# Five questions name parts of Flask, five use plain words. The search finds all of them now.
NUMBERS = (1, 3, 5, 7, 13, 21, 23, 24, 28, 29)
# So many first records of each search get into the file: these are the hardest competitors.
COMPETITORS = 10
MAX_CHARS = 1000


def pack(numbers: list[float]) -> str:
    """Two bytes for a number are enough for the search and make the file much smaller."""
    return base64.b64encode(np.array(numbers, dtype="<f2").tobytes()).decode()


def clean(text: str) -> str:
    """Remove the lines with e-mail addresses, such as Co-authored-by, and the end of long texts."""
    lines = [line for line in text.splitlines() if not re.search(r"\S@\S+\.\S", line)]
    return "\n".join(lines)[:MAX_CHARS]


def main() -> None:
    all_questions = load(FLASK.questions)
    chosen = [all_questions[number - 1] for number in NUMBERS]
    rewritten = rewrite_all([question["russian"] for question in chosen], "claude", FLASK.repo)
    keys, vectors = set(), {}
    for question, queries in zip(chosen, rewritten, strict=True):
        for text in [question["russian"], *queries]:
            vectors[text] = pack(embed_question(text, QUESTION_TASK))
            for way in ("meaning", "words"):
                found = search(text, way=way, limit=COMPETITORS, repo=FLASK.repo)
                keys.update((record.kind, record.id) for record in found)
    commits = [id_ for kind, id_ in keys if kind == "commit"]
    pull_requests = [int(id_) for kind, id_ in keys if kind == "pull request"]
    with db.connect() as conn:
        [repo_id] = conn.execute(
            "SELECT id FROM repositories WHERE name = %s", [FLASK.repo]
        ).fetchone()
        rows = conn.execute(
            "SELECT 'commit', sha, authored_at::date::text, message, embedding::text FROM commits"
            " WHERE repo_id = %(repo)s AND sha = ANY(%(commits)s)"
            " UNION ALL SELECT 'pull request', number::text, created_at::date::text,"
            " concat_ws(E'\\n\\n', title, body), embedding::text FROM pull_requests"
            " WHERE repo_id = %(repo)s AND number = ANY(%(pulls)s) ORDER BY 1, 2",
            {"repo": repo_id, "commits": commits, "pulls": pull_requests},
        ).fetchall()
        links = conn.execute(
            "SELECT source_id, target_number FROM links WHERE repo_id = %s AND kind = 'part_of'"
            " AND source_id = ANY(%s) AND target_number = ANY(%s) ORDER BY 1, 2",
            [repo_id, commits, pull_requests],
        ).fetchall()
    data = {
        "source": "https://github.com/pallets/flask",
        "questions": [
            {"question": q["russian"], "queries": queries, "sources": q["sources"]}
            for q, queries in zip(chosen, rewritten, strict=True)
        ],
        "records": [
            {"kind": kind, "id": id_, "date": day, "text": clean(text), "vector": pack(numbers)}
            for kind, id_, day, text, vector in rows
            for numbers in [json.loads(vector)]
        ],
        "links": links,
        "vectors": vectors,
    }
    FILE.parent.mkdir(exist_ok=True)
    FILE.write_text(json.dumps(data, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")
    print(f"{len(rows)} records, {len(links)} links, {FILE.stat().st_size // 1024} KB")


if __name__ == "__main__":
    main()
