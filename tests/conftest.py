"""Fixtures shared by the tests."""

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


@pytest.fixture(autouse=True)
def no_github_token(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests must not call the real GitHub, even if the token is set in .env."""
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)


@pytest.fixture(autouse=True)
def no_langfuse(monkeypatch: pytest.MonkeyPatch) -> None:
    """Tests must not add their steps to the real traces."""
    monkeypatch.delenv("LANGFUSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("LANGFUSE_SECRET_KEY", raising=False)


@pytest.fixture
def alembic_config() -> Config:
    return Config(toml_file=Path(__file__).parent.parent / "pyproject.toml")


@pytest.fixture
def empty_database(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """Create a database for one test, make the code use it, and delete it afterwards.

    The real data is never touched.
    """
    # In CI a missing configuration must fail the test, not skip it. See test_db.py.
    if "POSTGRES_HOST" not in os.environ and "CI" not in os.environ:
        pytest.skip("needs a running database")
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
def migrated_database(empty_database: None, alembic_config: Config) -> Iterator[psycopg.Connection]:
    """Connect to a temporary database that has all the tables and no data."""
    command.upgrade(alembic_config, "head")
    with db.connect() as connection:
        yield connection
