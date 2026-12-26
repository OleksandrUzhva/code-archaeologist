"""Check what the tools of the agent return to the model."""

import inspect
import os
import subprocess
from collections.abc import Iterator
from pathlib import Path

import psycopg
import pytest

from archaeologist import tools
from archaeologist.tools import Repository

REPO = Repository("unused", "pallets/flask")


@pytest.fixture
def conn(migrated_database: psycopg.Connection) -> Iterator[psycopg.Connection]:
    """A commit is part of PR 7, which closes issue 5. Another project has the same numbers."""
    migrated_database.autocommit = True
    for command in (
        "INSERT INTO repositories (name) VALUES ('pallets/flask'), ('other/shop')",
        "INSERT INTO commits (repo_id, sha, author, authored_at, committed_at, message) VALUES"
        " (1, 'abc111', 'Ann', '2020-05-01', '2020-05-01', 'Start faster'),"
        " (1, 'abd222', 'Bob', '2020-05-02', '2020-05-02', 'Fix a typo'),"
        " (2, 'abc111', 'Eve', '2020-05-03', '2020-05-03', 'Sell more')",
        "INSERT INTO files_changed (repo_id, commit_sha, path) VALUES"
        " (1, 'abc111', 'src/app.py'), (1, 'abc111', 'README.md'), (2, 'abc111', 'shop.py')",
        "INSERT INTO pull_requests (repo_id, number, title, body, state, created_at, merged_at)"
        " VALUES (1, 7, 'Faster start', 'closes #5', 'closed', '2020-05-01', '2020-06-02'),"
        " (2, 7, 'New shop', '', 'open', now(), NULL)",
        "INSERT INTO issues (repo_id, number, title, body, state, created_at) VALUES"
        " (1, 5, 'Slow start', 'It takes a minute', 'closed', '2020-04-01'),"
        " (2, 5, 'No goods', NULL, 'open', now())",
        "INSERT INTO comments (kind, id, repo_id, number, author, body, created_at) VALUES"
        " ('discussion', 2, 1, 5, 'bob', 'Because of the cache', '2020-04-03'),"
        " ('discussion', 1, 1, 5, NULL, 'Why?', '2020-04-02'),"
        " ('review', 3, 1, 5, 'ann', '', '2020-04-04'),"
        " ('discussion', 4, 2, 5, 'eve', 'Buy some', '2020-04-02')",
        "INSERT INTO links (repo_id, source_kind, source_id, kind, target_number) VALUES"
        " (1, 'commit', 'abc111', 'part_of', 7), (1, 'commit', 'abc111', 'mentions', 5),"
        " (1, 'pull_request', '7', 'closes', 5)",
    ):
        migrated_database.execute(command)
    yield migrated_database


def git(repo: Path, *args: str, author: str = "Ann") -> str:
    """Run git without the personal settings of whoever runs the tests."""
    settings = {
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": author,
        "GIT_AUTHOR_EMAIL": "test@example.com",
        # In UTC it is still the day before.
        "GIT_AUTHOR_DATE": "2026-03-02T01:00:00+03:00",
        "GIT_COMMITTER_NAME": author,
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    result = subprocess.run(
        ["git", "-C", repo, *args],
        check=True,
        capture_output=True,
        text=True,
        env=os.environ | settings,
    )
    return result.stdout.strip()


def test_blame_finds_the_last_commit_of_the_line(tmp_path: Path) -> None:
    git(tmp_path, "init")
    (tmp_path / "app.py").write_text("first\nsecond\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-m", "Start", author="Ann")
    (tmp_path / "app.py").write_text("first\nchanged\n")
    git(tmp_path, "commit", "-a", "-m", "Change", author="Bob")
    repo = Repository(str(tmp_path), "unused")

    first, second = tools.get_blame(repo, "app.py", 1), tools.get_blame(repo, "app.py", 2)

    old, new = git(tmp_path, "log", "--format=%h", "--reverse").split()
    assert first == f"commit {old}, author Ann, date 2026-03-01"
    assert second == f"commit {new}, author Bob, date 2026-03-01"


def test_commit_leads_to_its_pull_request(conn: psycopg.Connection) -> None:
    assert tools.get_commit(REPO, "abc") == (
        "commit abc111, author Ann, date 2020-05-01\n"
        "links: part of PR 7, mentions issue 5\n"
        "files: README.md, src/app.py\n"
        "message: Start faster"
    )


def test_commit_without_links_and_files_says_so(conn: psycopg.Connection) -> None:
    assert "links: none\nfiles: none\n" in tools.get_commit(REPO, "abd222")


@pytest.mark.parametrize("sha", ["ab", "fff", "", "%"])
def test_unclear_or_unknown_hash_is_explained(conn: psycopg.Connection, sha: str) -> None:
    assert tools.get_commit(REPO, sha) == f"There is no single commit {sha}"


def test_long_list_of_files_is_shortened(
    conn: psycopg.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tools, "MAX_FILES", 1)

    assert "files: README.md and 1 more\n" in tools.get_commit(REPO, "abc111")


def test_pull_request_leads_to_its_issue(conn: psycopg.Connection) -> None:
    assert tools.get_pr(REPO, 7) == (
        "PR 7, merged 2020-06-02\n"
        "links: closes issue 5\n"
        "title: Faster start\n"
        "text: closes #5\n"
        "discussion: none"
    )


def test_issue_has_its_discussion_in_order(conn: psycopg.Connection) -> None:
    assert tools.get_issue(REPO, 5) == (
        "issue 5, opened 2020-04-01, closed\n"
        "title: Slow start\n"
        "text: It takes a minute\n"
        "discussion: unknown: Why?\nbob: Because of the cache"
    )


def test_wrong_kind_of_number_is_explained(conn: psycopg.Connection) -> None:
    assert tools.get_pr(REPO, 5) == "There is no pull request 5, it can be an issue"
    assert tools.get_issue(REPO, 7) == "There is no issue 7, it can be a pull request"


def test_cut_text_says_that_it_is_not_complete() -> None:
    assert tools.cut(" short ", 5) == "short"
    assert tools.cut("too long", 3) == "too... (cut, 8 characters in total)"


def test_descriptions_match_the_functions() -> None:
    described = {}
    for tool in tools.DESCRIPTIONS:
        parameters = tool["function"]["parameters"]
        assert parameters["required"] == list(parameters["properties"])
        described[tool["function"]["name"]] = parameters["required"]

    # The first parameter is the repository: the program adds it, the model does not choose it.
    real = {name: list(inspect.signature(f).parameters)[1:] for name, f in tools.FUNCTIONS.items()}
    assert described == real
