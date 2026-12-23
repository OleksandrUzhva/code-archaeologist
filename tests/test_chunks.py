"""Check how files are cut into functions and classes and how the pieces are updated."""

import psycopg
import pytest

from archaeologist.chunks import Chunk, save_chunks, split_file

CODE = '''\
import os

LIMIT = 5


# Explains the function.
@cache
def load(
    path: str,
    *names,
) -> int:
    def inner():
        pass

    return 1


class Shop(Base):
    """Sells things."""

    size = 1

    def open(self):
        return 2

    async def close(self): ...

    color = "red"


print(load("x"))
'''


def test_every_function_and_method_is_one_piece() -> None:
    chunks = split_file("app.py", CODE)

    assert [(c.signature, c.start_line, c.end_line) for c in chunks] == [
        (None, 1, 3),
        ("load(path: str, *names) -> int", 6, 15),
        ("Shop(Base)", 18, 21),
        ("Shop.open(self)", 23, 24),
        ("Shop.close(self)", 26, 26),
        ("Shop(Base)", 28, 28),
        (None, 31, 31),
    ]
    assert chunks[1].content.startswith("# Explains the function.\n@cache\ndef load(")
    assert chunks[1].content.endswith("    return 1")
    assert chunks[0].path == "app.py"


def test_long_piece_is_cut_into_parts_with_the_same_signature() -> None:
    text = "def long():\n" + "    x = 1\n" * 199

    chunks = split_file("app.py", text)

    assert [(c.signature, c.start_line, c.end_line) for c in chunks] == [
        ("long()", 1, 150),
        ("long()", 151, 200),
    ]


def test_code_with_an_error_is_still_split() -> None:
    chunks = split_file(
        "app.py", "def good():\n    return 1\n\n\nx = = 2\n\n\ndef last():\n    pass\n"
    )

    assert {"good()", "last()"} <= {c.signature for c in chunks}


@pytest.mark.parametrize("text", ["", "\n", "  \n\n"])
def test_file_without_code_gives_nothing(text: str) -> None:
    assert split_file("__init__.py", text) == []


def test_rare_characters_do_not_shift_line_numbers() -> None:
    chunks = split_file("app.py", '"""Привет\x0c"""\n\n\ndef f():\n    pass\n')

    assert [(c.start_line, c.end_line) for c in chunks] == [(1, 1), (4, 5)]


@pytest.fixture
def conn(migrated_database: psycopg.Connection) -> psycopg.Connection:
    migrated_database.autocommit = True
    migrated_database.execute("INSERT INTO repositories (name) VALUES ('a/one'), ('a/two')")
    return migrated_database


def read(conn: psycopg.Connection, repo_id: int = 1) -> list[tuple]:
    return conn.execute(
        "SELECT signature, start_line, end_line, content, embedding_hash FROM code_chunks"
        " WHERE repo_id = %s ORDER BY path, start_line",
        [repo_id],
    ).fetchall()


def test_moved_functions_keep_their_embeddings(conn: psycopg.Connection) -> None:
    save_chunks(conn, 1, [Chunk("a.py", "a()", 1, 2, "a"), Chunk("a.py", "b()", 3, 4, "b")])
    conn.execute("UPDATE code_chunks SET embedding_hash = 'hash of ' || content")

    # The first function now starts where the second one was.
    save_chunks(conn, 1, [Chunk("a.py", "a()", 3, 4, "a"), Chunk("a.py", "b()", 5, 6, "b")])

    assert read(conn) == [("a()", 3, 4, "a", "hash of a"), ("b()", 5, 6, "b", "hash of b")]


def test_changed_function_loses_its_embedding(conn: psycopg.Connection) -> None:
    save_chunks(conn, 1, [Chunk("a.py", "a()", 1, 2, "old"), Chunk("a.py", "b()", 3, 4, "b")])
    conn.execute("UPDATE code_chunks SET embedding_hash = 'hash'")

    save_chunks(conn, 1, [Chunk("a.py", "a()", 1, 2, "new"), Chunk("a.py", "b()", 3, 4, "b")])

    assert read(conn) == [("a()", 1, 2, "new", None), ("b()", 3, 4, "b", "hash")]


def test_identical_functions_are_all_saved(conn: psycopg.Connection) -> None:
    twins = [Chunk("a.py", None, 1, 1, "x = 1"), Chunk("a.py", None, 5, 5, "x = 1")]

    save_chunks(conn, 1, twins)
    save_chunks(conn, 1, twins)

    assert [row[1] for row in read(conn)] == [1, 5]


def test_deleted_code_disappears_only_from_its_repository(conn: psycopg.Connection) -> None:
    for repo_id in (1, 2):
        save_chunks(conn, repo_id, [Chunk("a.py", None, 1, 1, "x"), Chunk("a.py", None, 3, 3, "y")])

    save_chunks(conn, 1, [Chunk("a.py", None, 1, 1, "x")])
    assert len(read(conn, 1)) == 1

    save_chunks(conn, 1, [])
    assert read(conn, 1) == []
    assert len(read(conn, 2)) == 2
