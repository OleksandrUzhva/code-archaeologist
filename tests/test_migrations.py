"""The migrations run in a temporary database, so the real data is never touched."""

import os
from collections.abc import Iterator
from pathlib import Path
from uuid import uuid4

import psycopg
import pytest
from alembic import command
from alembic.config import Config
from psycopg import sql

from archaeologist import db

no_database = "POSTGRES_HOST" not in os.environ and "CI" not in os.environ
pytestmark = pytest.mark.skipif(no_database, reason="needs a running database")

CONFIG = Config(toml_file=Path(__file__).parent.parent / "pyproject.toml")
TABLES = {"repositories", "commits", "files_changed", "pull_requests", "issues", "comments"}


@pytest.fixture
def empty_database(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Create a database for one test, make the code use it, and delete it afterwards."""
    name = f"test_{uuid4().hex}"
    with db.connect() as admin:
        admin.autocommit = True  # PostgreSQL cannot create a database inside a transaction
        admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        try:
            with monkeypatch.context() as patch:
                patch.setenv("POSTGRES_DB", name)
                yield
        finally:
            admin.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))


@pytest.fixture
def conn(empty_database: None) -> Iterator[psycopg.Connection]:
    """Connect to a migrated database with one repository (id 1) and one commit (abc)."""
    command.upgrade(CONFIG, "head")
    with db.connect() as connection:
        connection.execute("INSERT INTO repositories (name) VALUES ('pallets/flask')")
        add_commit(connection, repo_id=1)
        yield connection


def table_names() -> set[str]:
    with db.connect() as connection:
        rows = connection.execute("SELECT tablename FROM pg_tables WHERE schemaname = 'public'")
        return {name for (name,) in rows}


def add_commit(connection: psycopg.Connection, repo_id: int) -> None:
    connection.execute(
        "INSERT INTO commits VALUES (%s, 'abc', 'Anna', now(), now(), 'Check empty name')",
        [repo_id],
    )


def add_file(connection: psycopg.Connection, commit_sha: str) -> None:
    connection.execute(
        "INSERT INTO files_changed (repo_id, commit_sha, path) VALUES (1, %s, 'app.py')",
        [commit_sha],
    )


def add_issue(connection: psycopg.Connection, repo_id: int) -> None:
    connection.execute(
        "INSERT INTO issues (repo_id, number, title, state, created_at)"
        " VALUES (%s, 45, 'Crash', 'open', now())",
        [repo_id],
    )


def add_comment(connection: psycopg.Connection, kind: str) -> None:
    connection.execute(
        "INSERT INTO comments (kind, id, repo_id, number, created_at)"
        " VALUES (%s, 9001, 1, 45, now())",
        [kind],
    )


def test_upgrade_creates_tables_and_downgrade_removes_them(empty_database: None) -> None:
    command.upgrade(CONFIG, "head")
    assert table_names() == TABLES | {"alembic_version"}

    command.downgrade(CONFIG, "base")
    assert table_names() == {"alembic_version"}


def test_second_upgrade_keeps_the_data(conn: psycopg.Connection) -> None:
    conn.commit()

    command.upgrade(CONFIG, "head")

    assert conn.execute("SELECT sha FROM commits").fetchall() == [("abc",)]


def test_same_file_of_a_commit_is_rejected_twice(conn: psycopg.Connection) -> None:
    add_file(conn, "abc")

    with pytest.raises(psycopg.errors.UniqueViolation):
        add_file(conn, "abc")


def test_file_of_unknown_commit_is_rejected(conn: psycopg.Connection) -> None:
    with pytest.raises(psycopg.errors.ForeignKeyViolation):
        add_file(conn, "unknown")


def test_repositories_can_have_the_same_issue_number(conn: psycopg.Connection) -> None:
    conn.execute("INSERT INTO repositories (name) VALUES ('django/django')")
    add_issue(conn, repo_id=1)
    add_issue(conn, repo_id=2)

    with pytest.raises(psycopg.errors.UniqueViolation):
        add_issue(conn, repo_id=2)


def test_comments_of_different_kinds_can_have_the_same_id(conn: psycopg.Connection) -> None:
    add_comment(conn, "discussion")
    add_comment(conn, "review")

    with pytest.raises(psycopg.errors.CheckViolation):
        add_comment(conn, "unknown")
