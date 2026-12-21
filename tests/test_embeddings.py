"""Check that the database stores and compares embeddings."""

from collections.abc import Iterator

import psycopg
import pytest


def vector(*numbers: float, size: int = 1024) -> str:
    """Write a vector the way pgvector reads it: the given numbers first, then zeros."""
    padded = list(numbers) + [0] * (size - len(numbers))
    return str(padded)


def set_embedding(connection: psycopg.Connection, sha: str, embedding: str) -> None:
    connection.execute("UPDATE commits SET embedding = %s WHERE sha = %s", [embedding, sha])


@pytest.fixture
def conn(migrated_database: psycopg.Connection) -> Iterator[psycopg.Connection]:
    """Add one repository with the commits "speed" and "docs"."""
    migrated_database.execute("INSERT INTO repositories (name) VALUES ('pallets/flask')")
    for sha in ("speed", "docs"):
        migrated_database.execute(
            "INSERT INTO commits (repo_id, sha, author, authored_at, committed_at, message)"
            " VALUES (1, %s, 'Anna', now(), now(), 'Message')",
            [sha],
        )
    yield migrated_database


def test_embedding_is_empty_until_it_is_calculated(conn: psycopg.Connection) -> None:
    rows = conn.execute("SELECT embedding FROM commits").fetchall()

    assert rows == [(None,), (None,)]


@pytest.mark.parametrize("table", ["commits", "pull_requests"])
def test_both_tables_have_embeddings_of_the_same_size(conn: psycopg.Connection, table: str) -> None:
    row = conn.execute(
        "SELECT format_type(atttypid, atttypmod) FROM pg_attribute"
        " WHERE attrelid = %s::regclass AND attname = 'embedding'",
        [table],
    ).fetchone()

    assert row == ("vector(1024)",)


def test_embedding_of_another_size_is_rejected(conn: psycopg.Connection) -> None:
    with pytest.raises(psycopg.errors.DataException, match="expected 1024 dimensions, not 768"):
        set_embedding(conn, "speed", vector(1, size=768))


def test_closest_commit_comes_first(conn: psycopg.Connection) -> None:
    set_embedding(conn, "speed", vector(0.9, 0.1))
    set_embedding(conn, "docs", vector(0.1, 0.9))
    question = vector(1, 0)

    rows = conn.execute(
        "SELECT sha, embedding <=> %s::vector FROM commits ORDER BY 2", [question]
    ).fetchall()

    assert [sha for sha, _ in rows] == ["speed", "docs"]
    # The operator returns a distance: 1 minus the cosine similarity.
    assert rows[0][1] == pytest.approx(0.0061, abs=0.0001)
