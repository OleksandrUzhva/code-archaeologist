"""Check how files are cut into pieces and how the pieces are updated."""

import psycopg
import pytest

from archaeologist.chunks import Chunk, save_chunks, split_file


def test_file_is_cut_every_fifty_lines() -> None:
    text = "".join(f"line {number}\n" for number in range(1, 121))

    chunks = split_file("app.py", text)

    assert [(c.start_line, c.end_line) for c in chunks] == [(1, 50), (51, 100), (101, 120)]
    assert chunks[1].content.startswith("line 51\n")
    assert chunks[1].content.endswith("\nline 100")


@pytest.mark.parametrize("text", ["", "\n", "  \n\n"])
def test_file_without_code_gives_nothing(text: str) -> None:
    assert split_file("__init__.py", text) == []


def test_rare_characters_do_not_shift_line_numbers() -> None:
    [chunk] = split_file("app.py", "a\x0cb\nc\n")

    assert (chunk.start_line, chunk.end_line) == (1, 2)


@pytest.fixture
def conn(migrated_database: psycopg.Connection) -> psycopg.Connection:
    migrated_database.autocommit = True
    migrated_database.execute("INSERT INTO repositories (name) VALUES ('a/one'), ('a/two')")
    return migrated_database


def read(conn: psycopg.Connection, repo_id: int = 1) -> list[tuple]:
    return conn.execute(
        "SELECT path, start_line, end_line, content, embedding_hash FROM code_chunks"
        " WHERE repo_id = %s ORDER BY path, start_line",
        [repo_id],
    ).fetchall()


def test_only_changed_pieces_lose_their_embeddings(conn: psycopg.Connection) -> None:
    save_chunks(conn, 1, [Chunk("a.py", 1, 50, "old"), Chunk("a.py", 51, 60, "same")])
    conn.execute("UPDATE code_chunks SET embedding_hash = 'hash'")

    save_chunks(conn, 1, [Chunk("a.py", 1, 49, "new"), Chunk("a.py", 51, 60, "same")])

    assert read(conn) == [("a.py", 1, 49, "new", None), ("a.py", 51, 60, "same", "hash")]


def test_deleted_code_disappears_only_from_its_repository(conn: psycopg.Connection) -> None:
    for repo_id in (1, 2):
        save_chunks(conn, repo_id, [Chunk("a.py", 1, 50, "x"), Chunk("a.py", 51, 60, "y")])

    save_chunks(conn, 1, [Chunk("a.py", 1, 50, "x")])
    assert len(read(conn, 1)) == 1

    save_chunks(conn, 1, [])
    assert read(conn, 1) == []
    assert len(read(conn, 2)) == 2
