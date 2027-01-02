"""Connection to the PostgreSQL database."""

import os
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar

import psycopg

# Every thread has its own value, so one investigation does not limit another.
only_reading = ContextVar("only_reading", default=False)


@contextmanager
def read_only() -> Iterator[None]:
    """Make PostgreSQL refuse any change through the connections opened inside "with"."""
    previous = only_reading.set(True)
    try:
        yield
    finally:
        only_reading.reset(previous)


def connect() -> psycopg.Connection:
    """Open a connection using the POSTGRES_* environment variables."""
    return psycopg.connect(
        host=os.environ["POSTGRES_HOST"],
        port=os.environ["POSTGRES_PORT"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
        dbname=os.environ["POSTGRES_DB"],
        connect_timeout=5,
        options="-c default_transaction_read_only=on" if only_reading.get() else "",
    )


def server_version() -> str:
    """Ask the server for its version, which also proves that the connection works."""
    with connect() as conn:
        row = conn.execute("SHOW server_version").fetchone()
    assert row is not None  # SHOW always returns exactly one row
    return row[0]


if __name__ == "__main__":
    print(f"Connected to PostgreSQL {server_version()}")
