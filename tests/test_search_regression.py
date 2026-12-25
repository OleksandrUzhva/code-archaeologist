"""Check that the search still finds the right records for ten real questions.

It works on a small part of the history of Flask with saved embeddings and queries, so neither
Ollama nor Claude is needed. Few records are easier to search in, so the numbers are higher than
the real ones: they only show that the search is not broken. The quality is measured by make eval.
"""

import base64
import json
import struct
from pathlib import Path

import psycopg
import pytest

from archaeologist import search
from archaeologist.context import MAX_FOUND, MAX_RECORDS, WAY, remove_repeats
from archaeologist.embed import MODEL
from archaeologist.metrics import get_mrr, get_recall

FILE = Path(__file__).parent / "data" / "search_regression.json"
REPO = "pallets/flask"
# It is 0.80 now. One right record may move from the first place to the second one, not more.
MIN_MRR = 0.75


def unpack(text: str) -> str:
    numbers = base64.b64decode(text)
    return str(list(struct.unpack(f"<{len(numbers) // 2}e", numbers)))


@pytest.fixture
def data(migrated_database: psycopg.Connection, monkeypatch: pytest.MonkeyPatch) -> dict:
    """Fill the database and replace the model with the saved embeddings of the questions."""
    data = json.loads(FILE.read_text(encoding="utf-8"))
    conn = migrated_database
    conn.autocommit = True
    conn.execute("INSERT INTO repositories (name) VALUES (%s)", [REPO])
    rows = {"commit": [], "pull request": []}
    for record in data["records"]:
        values = [record["id"], record["date"], record["text"], unpack(record["vector"]), MODEL]
        rows[record["kind"]].append(values)
    with conn.cursor() as cursor:
        cursor.executemany(
            "INSERT INTO commits (repo_id, sha, author, authored_at, committed_at, message,"
            " embedding, embedding_model)"
            " VALUES (1, %s, 'x', %s, now(), %s, %s::vector, %s)",
            rows["commit"],
        )
        cursor.executemany(
            "INSERT INTO pull_requests (repo_id, number, state, created_at, title,"
            " embedding, embedding_model) VALUES (1, %s, 'closed', %s, %s, %s::vector, %s)",
            rows["pull request"],
        )
        cursor.executemany(
            "INSERT INTO links (repo_id, source_kind, source_id, kind, target_number)"
            " VALUES (1, 'commit', %s, 'part_of', %s)",
            data["links"],
        )
    vectors = {text: json.loads(unpack(vector)) for text, vector in data["vectors"].items()}
    monkeypatch.setattr(search, "embed_question", lambda text, task=None: vectors[text])
    data["conn"] = conn
    return data


def find_place(data: dict, question: dict) -> int | None:
    """Search in the same way as ask and return the place of the first right record."""
    found = search.search(
        question["question"], way=WAY, limit=MAX_FOUND, queries=question["queries"], repo=REPO
    )
    for place, record in enumerate(remove_repeats(data["conn"], found), start=1):
        if record.id in question["sources"] or record.id[:8] in question["sources"]:
            return place
    return None


def test_search_still_finds_the_right_records(data) -> None:
    places = [find_place(data, question) for question in data["questions"]]

    assert get_recall(places, MAX_RECORDS) == 1, f"Some right records are lost: {places}"
    assert get_mrr(places) >= MIN_MRR, f"The right records are lower than before: {places}"
