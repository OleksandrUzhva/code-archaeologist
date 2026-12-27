"""Check the walk over the links between records."""

from collections.abc import Iterator

import psycopg
import pytest

from archaeologist.graph import Node, find_related

REPO = "pallets/flask"


@pytest.fixture
def conn(migrated_database: psycopg.Connection) -> Iterator[psycopg.Connection]:
    """Commit "fix" is part of PR 7, which closes issue 5. PR 8 mentions issue 5 too.

    Commit "docs" is related to them only by the file app.py.
    """
    for command in (
        "INSERT INTO repositories (name) VALUES ('pallets/flask'), ('other/shop')",
        "INSERT INTO commits (repo_id, sha, author, authored_at, committed_at, message) VALUES"
        " (1, 'fix', 'Ann', now(), now(), 'Fix'), (1, 'docs', 'Ann', now(), now(), 'Docs'),"
        " (2, 'sell', 'Eve', now(), now(), 'Sell')",
        "INSERT INTO files_changed (repo_id, commit_sha, path) VALUES"
        " (1, 'fix', 'app.py'), (1, 'docs', 'app.py'), (2, 'sell', 'app.py')",
        "INSERT INTO pull_requests (repo_id, number, title, state, created_at) VALUES"
        " (1, 7, 'Fix', 'closed', now()), (1, 8, 'Try', 'closed', now()),"
        " (2, 9, 'Shop', 'open', now())",
        "INSERT INTO issues (repo_id, number, title, state, created_at) VALUES"
        " (1, 5, 'Broken', 'closed', now()), (2, 5, 'No goods', 'open', now())",
        "INSERT INTO links (repo_id, source_kind, source_id, kind, target_number) VALUES"
        " (1, 'commit', 'fix', 'part_of', 7), (1, 'commit', 'squashed', 'part_of', 7),"
        " (1, 'pull_request', '7', 'closes', 5), (1, 'pull_request', '8', 'mentions', 5),"
        " (2, 'pull_request', '9', 'closes', 5)",
    ):
        migrated_database.execute(command)
    yield migrated_database


def test_goes_from_a_commit_to_its_issue(conn: psycopg.Connection) -> None:
    assert find_related(conn, REPO, "commit", "fix", depth=2) == [
        Node("pull_request", "7", 1, "part_of", False, "commit", "fix"),
        Node("file", "app.py", 1, "changes", False, "commit", "fix"),
        Node("issue", "5", 2, "closes", False, "pull_request", "7"),
    ]


def test_goes_back_from_an_issue(conn: psycopg.Connection) -> None:
    """The unknown commit "squashed" and the other project with issue 5 are not shown."""
    assert find_related(conn, REPO, "issue", "5", depth=3) == [
        Node("pull_request", "7", 1, "closes", True, "issue", "5"),
        Node("pull_request", "8", 1, "mentions", True, "issue", "5"),
        Node("commit", "fix", 2, "part_of", True, "pull_request", "7"),
        Node("file", "app.py", 3, "changes", False, "commit", "fix"),
    ]


def test_stops_at_the_depth(conn: psycopg.Connection) -> None:
    found = find_related(conn, REPO, "issue", "5", depth=1)
    assert [node.id for node in found] == ["7", "8"]


def test_does_not_go_through_a_file(conn: psycopg.Connection) -> None:
    assert "docs" not in [node.id for node in find_related(conn, REPO, "commit", "fix", depth=3)]


def test_can_start_from_a_file(conn: psycopg.Connection) -> None:
    found = find_related(conn, REPO, "file", "app.py", depth=1)
    assert [node.id for node in found] == ["fix", "docs"]


def test_strongest_link_is_kept(conn: psycopg.Connection) -> None:
    """The commit names the number of its pull request, but being a part of it says more."""
    conn.execute("INSERT INTO links VALUES (1, 'commit', 'fix', 'mentions', 7)")

    assert find_related(conn, REPO, "commit", "fix")[0].link == "part_of"


def test_unknown_record_has_no_relations(conn: psycopg.Connection) -> None:
    assert find_related(conn, REPO, "issue", "404") == []


@pytest.mark.parametrize("depth", [0, 4])
def test_rejects_a_wrong_depth(conn: psycopg.Connection, depth: int) -> None:
    with pytest.raises(ValueError, match="from 1 to 3"):
        find_related(conn, REPO, "issue", "5", depth)
