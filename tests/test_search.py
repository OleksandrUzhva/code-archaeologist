"""Check that the search returns the closest commits and pull requests."""

from collections.abc import Iterator

import psycopg
import pytest

from archaeologist import embed, search

MODEL = embed.MODEL


def vector(*numbers: float) -> list[float]:
    return list(numbers) + [0] * (1024 - len(numbers))


def add_commit(conn: psycopg.Connection, sha: str, embedding: list | None, model: str | None):
    conn.execute(
        "INSERT INTO commits (repo_id, sha, author, authored_at, committed_at, message,"
        " embedding, embedding_model)"
        " VALUES (1, %s, 'Anna', '2020-05-01', now(), %s, %s::vector, %s)",
        [sha, f"Title of {sha}\n\nDetails", embedding and str(embedding), model],
    )


@pytest.fixture
def conn(
    migrated_database: psycopg.Connection, monkeypatch: pytest.MonkeyPatch
) -> Iterator[psycopg.Connection]:
    """Add one repository. The fake model turns every question into the vector (1, 0, ...)."""
    monkeypatch.setattr(search, "embed_question", lambda question: vector(1))
    migrated_database.autocommit = True
    migrated_database.execute("INSERT INTO repositories (name) VALUES ('pallets/flask')")
    yield migrated_database


def test_closest_commits_and_pull_requests_come_first(conn) -> None:
    add_commit(conn, "far", vector(0, 1), MODEL)
    add_commit(conn, "near", vector(1, 0), MODEL)
    conn.execute(
        "INSERT INTO pull_requests (repo_id, number, title, state, created_at,"
        " embedding, embedding_model) VALUES (1, 7, 'Faster', 'open', now(), %s::vector, %s)",
        [str(vector(1, 1)), MODEL],
    )

    results = search.search("What is faster?")

    assert [result.id for result in results] == ["near", "7", "far"]
    assert [result.distance for result in results] == pytest.approx([0, 0.293, 1], abs=0.001)


def test_result_has_title_and_link(conn) -> None:
    add_commit(conn, "abc", vector(1), MODEL)
    conn.execute(
        "INSERT INTO pull_requests (repo_id, number, title, state, created_at,"
        " embedding, embedding_model) VALUES (1, 7, 'Faster', 'open', now(), %s::vector, %s)",
        [str(vector(1, 1)), MODEL],
    )

    commit, pull_request = search.search("What is faster?")

    assert commit.title == "Title of abc"
    assert commit.url == "https://github.com/pallets/flask/commit/abc"
    assert pull_request.title == "Faster"
    assert pull_request.url == "https://github.com/pallets/flask/pull/7"


def test_only_ten_results_are_returned(conn) -> None:
    for number in range(12):
        add_commit(conn, f"c{number:02}", vector(1, number), MODEL)

    results = search.search("What is faster?")

    assert [result.id for result in results] == [f"c{number:02}" for number in range(10)]


def test_missing_embeddings_and_other_models_are_skipped(conn) -> None:
    add_commit(conn, "good", vector(0, 1), MODEL)
    add_commit(conn, "empty", None, None)
    add_commit(conn, "other", vector(1), "another-model")

    assert [result.id for result in search.search("What is faster?")] == ["good"]


def test_question_gets_an_instruction(monkeypatch) -> None:
    sent = []
    monkeypatch.setattr(embed, "embed", lambda texts: sent.extend(texts) or [[0.5]])

    assert embed.embed_question("Why?") == [0.5]
    assert sent[0].startswith("Instruct: Given a question")
    assert sent[0].endswith("\nQuery:Why?")
