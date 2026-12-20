"""Save the history of a repository to the database."""

from collections.abc import Iterable

import psycopg

from archaeologist import db
from archaeologist.git_history import Commit, read_history, repository_name


def sync(repo: str) -> tuple[int, int]:
    """Save the commits and return how many were added and how many were already there."""
    name = repository_name(repo)
    with db.connect() as conn:
        # Without autocommit all commits would be one long transaction.
        conn.autocommit = True
        return save_history(conn, get_repo_id(conn, name), read_history(repo))


def get_repo_id(conn: psycopg.Connection, name: str) -> int:
    """Find the repository by name, add it if it is new."""
    conn.execute(
        "INSERT INTO repositories (name) VALUES (%s) ON CONFLICT (name) DO NOTHING", [name]
    )
    row = conn.execute("SELECT id FROM repositories WHERE name = %s", [name]).fetchone()
    assert row is not None  # the line above has just added it
    return row[0]


def save_history(
    conn: psycopg.Connection, repo_id: int, commits: Iterable[Commit]
) -> tuple[int, int]:
    added = known = 0
    for commit in commits:
        if save_commit(conn, repo_id, commit):
            added += 1
        else:
            known += 1
    return added, known


def save_commit(conn: psycopg.Connection, repo_id: int, commit: Commit) -> bool:
    """Save the commit with its files. Return False if it is already in the database."""
    # A transaction saves either everything or nothing, so a known commit always has its files.
    with conn.transaction():
        result = conn.execute(
            """
            INSERT INTO commits (repo_id, sha, author, authored_at, committed_at, message)
            VALUES (%s, %s, %s, %s, %s, %s)
            ON CONFLICT (repo_id, sha) DO NOTHING
            """,
            [
                repo_id,
                commit.sha,
                commit.author,
                commit.authored_at,
                commit.committed_at,
                commit.message,
            ],
        )
        if result.rowcount == 0:
            return False
        with conn.cursor() as cursor:
            cursor.executemany(
                """
                INSERT INTO files_changed (repo_id, commit_sha, path, added, deleted, diff)
                VALUES (%s, %s, %s, %s, %s, %s)
                """,
                [
                    (repo_id, commit.sha, file.path, file.added, file.deleted, file.diff)
                    for file in commit.files
                ],
            )
    return True
