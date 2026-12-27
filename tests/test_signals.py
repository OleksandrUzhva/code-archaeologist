"""Check the numbers counted over the whole history."""

from collections.abc import Iterator

import psycopg
import pytest

from archaeologist import signals
from archaeologist.signals import (
    Companion,
    LinkedIssue,
    find_changed_together,
    find_linked_issues,
)

REPO = "pallets/flask"


def add_commit(conn: psycopg.Connection, sha: str, *paths: str, repo_id: int = 1) -> None:
    conn.execute(
        "INSERT INTO commits (repo_id, sha, author, authored_at, committed_at, message)"
        " VALUES (%s, %s, 'Ann', now(), now(), 'Change')",
        [repo_id, sha],
    )
    for path in paths:
        conn.execute(
            "INSERT INTO files_changed (repo_id, commit_sha, path) VALUES (%s, %s, %s)",
            [repo_id, sha, path],
        )


@pytest.fixture
def conn(
    migrated_database: psycopg.Connection, monkeypatch: pytest.MonkeyPatch
) -> Iterator[psycopg.Connection]:
    """app.py changes 4 times: 3 times with its test and once alone."""
    migrated_database.autocommit = True
    monkeypatch.setattr(signals, "MAX_FILES", 3)
    migrated_database.execute(
        "INSERT INTO repositories (name) VALUES ('pallets/flask'), ('other/shop')"
    )
    add_commit(migrated_database, "a", "app.py", "test_app.py", "README.md")
    add_commit(migrated_database, "b", "app.py", "test_app.py")
    add_commit(migrated_database, "c", "app.py", "test_app.py")
    add_commit(migrated_database, "d", "app.py")
    yield migrated_database


def test_share_shows_how_often_files_change_together(conn: psycopg.Connection) -> None:
    """README.md is left out: one common commit can be a coincidence."""
    found = find_changed_together(REPO, "app.py")

    assert found == [Companion("test_app.py", together=3, total=4)]
    assert found[0].share == 0.75


def test_share_depends_on_the_file_you_start_from(conn: psycopg.Connection) -> None:
    assert find_changed_together(REPO, "test_app.py")[0].share == 1


def test_big_commits_and_other_projects_do_not_count(conn: psycopg.Connection) -> None:
    add_commit(conn, "format", "app.py", "test_app.py", "one.py", "two.py")
    add_commit(conn, "shop", "app.py", "test_app.py", repo_id=2)

    assert find_changed_together(REPO, "app.py") == [Companion("test_app.py", 3, 4)]


def test_unknown_file_has_no_companions(conn: psycopg.Connection) -> None:
    assert find_changed_together(REPO, "no.py") == []


def test_issues_with_most_links_come_first(conn: psycopg.Connection) -> None:
    conn.execute(
        "INSERT INTO issues (repo_id, number, title, state, created_at) VALUES"
        " (1, 5, 'Slow', 'closed', now()), (1, 6, 'Broken', 'open', now()),"
        " (2, 5, 'No goods', 'open', now())"
    )
    conn.execute(
        "INSERT INTO links (repo_id, source_kind, source_id, kind, target_number) VALUES"
        " (1, 'commit', 'a', 'mentions', 5), (1, 'commit', 'b', 'closes', 6),"
        " (1, 'pull_request', '7', 'closes', 6), (2, 'pull_request', '7', 'closes', 5)"
    )

    assert find_linked_issues(REPO) == [
        LinkedIssue(6, "Broken", commits=1, pull_requests=1),
        LinkedIssue(5, "Slow", commits=1, pull_requests=0),
    ]
    assert len(find_linked_issues(REPO, limit=1)) == 1
