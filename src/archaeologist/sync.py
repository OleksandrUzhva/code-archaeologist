"""Save the history of a repository to the database."""

import os
from collections.abc import Iterable

import psycopg

from archaeologist import db, github
from archaeologist.chunks import save_chunks, split_file
from archaeologist.git_history import (
    Commit,
    list_commits,
    read_commits,
    read_files,
    repository_name,
)
from archaeologist.links import save_text_links
from archaeologist.sync_github import sync_github


def sync(repo: str, full: bool = False) -> None:
    """Save new commits, then the changes from GitHub, and print the result."""
    name = repository_name(repo)
    with db.connect() as conn:
        # Without autocommit the whole run would be one long transaction.
        conn.autocommit = True
        repo_id = get_repo_id(conn, name)
        shas = list_commits(repo)
        new = find_new(conn, repo_id, shas)
        save_history(conn, repo_id, read_commits(repo, new))
        print(f"Commits added: {len(new)}, already saved: {len(shas) - len(new)}")

        files = list(read_files(repo, ".py"))
        chunks = [chunk for path, text in files for chunk in split_file(path, text)]
        save_chunks(conn, repo_id, chunks)
        print(f"Code files: {len(files)}, pieces: {len(chunks)}")

        token = os.environ.get("GITHUB_TOKEN")
        if token:
            with github.create_client(token) as client:
                counts = sync_github(conn, client, repo_id, name, full)
            for what, count in counts.items():
                print(f"GitHub {what}: {count}")
        else:
            print("GitHub data is not loaded: GITHUB_TOKEN is not set")

        links = save_text_links(conn, repo_id, name)
        print(f"Links found in texts: {links['mentions']} mentions, {links['closes']} closes")


def get_repo_id(conn: psycopg.Connection, name: str) -> int:
    """Find the repository by name, add it if it is new."""
    conn.execute(
        "INSERT INTO repositories (name) VALUES (%s) ON CONFLICT (name) DO NOTHING", [name]
    )
    row = conn.execute("SELECT id FROM repositories WHERE name = %s", [name]).fetchone()
    assert row is not None  # the line above has just added it
    return row[0]


def find_new(conn: psycopg.Connection, repo_id: int, shas: list[str]) -> list[str]:
    """Return the commits that are not in the database, in the same order."""
    rows = conn.execute("SELECT sha FROM commits WHERE repo_id = %s", [repo_id])
    saved = {sha for (sha,) in rows}
    return [sha for sha in shas if sha not in saved]


def save_history(conn: psycopg.Connection, repo_id: int, commits: Iterable[Commit]) -> None:
    for commit in commits:
        save_commit(conn, repo_id, commit)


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
