"""Check what the tools of the agent return to the model."""

import inspect
import os
import subprocess
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

import psycopg
import pytest

from archaeologist import tools
from archaeologist.search import CodeResult, Result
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


@pytest.fixture
def local(tmp_path: Path) -> Repository:
    """Ann adds a file with two lines, then Bob changes line 2."""
    git(tmp_path, "init")
    (tmp_path / "app.py").write_text("first\nsecond\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-m", "Start", author="Ann")
    (tmp_path / "app.py").write_text("first\nchanged\n")
    git(tmp_path, "commit", "-a", "-m", "Change", author="Bob")
    return Repository(str(tmp_path), "pallets/flask")


def get_hashes(repo: Repository) -> list[str]:
    return git(Path(repo.path), "log", "--format=%h").split()


def test_blame_finds_the_last_commit_of_the_line(local: Repository) -> None:
    new, old = get_hashes(local)

    first, second = tools.get_blame(local, "app.py", 1), tools.get_blame(local, "app.py", 2)

    assert first == f"commit {old}, author Ann, date 2026-03-01"
    assert second == f"commit {new}, author Bob, date 2026-03-01"


def test_history_of_a_file_includes_its_previous_name(local: Repository) -> None:
    git(Path(local.path), "mv", "app.py", "main.py")
    git(Path(local.path), "commit", "-m", "Rename")
    new, middle, old = get_hashes(local)

    assert tools.get_file_history(local, "main.py") == (
        f"{new} 2026-03-01 Rename\n{middle} 2026-03-01 Change\n{old} 2026-03-01 Start"
    )


def test_long_history_says_that_it_is_not_complete(
    local: Repository, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tools, "MAX_COMMITS", 1)

    title, note = tools.get_file_history(local, "app.py").splitlines()

    assert title.endswith("Change")
    assert note == "(only the last 1 commits are shown, there are older ones)"


def test_file_without_history_is_explained(local: Repository) -> None:
    assert tools.get_file_history(local, "no.py") == "There are no commits with the file no.py"


def test_file_is_read_with_line_numbers(local: Repository, monkeypatch: pytest.MonkeyPatch) -> None:
    assert tools.read_file(local, "app.py", 2, 50) == "app.py, lines 2-2 of 2\n2: changed"
    assert tools.read_file(local, "app.py", 0, 1) == "app.py, lines 1-1 of 2\n1: first"

    monkeypatch.setattr(tools, "MAX_LINES", 1)
    assert tools.read_file(local, "app.py", 1, 2) == "app.py, lines 1-1 of 2\n1: first"


@pytest.mark.parametrize("file", [".env", "../secret.txt"])
def test_only_saved_files_of_the_repository_can_be_read(local: Repository, file: str) -> None:
    (Path(local.path) / file).write_text("password")

    with pytest.raises(ValueError, match="Git cannot read"):
        tools.read_file(local, file, 1, 5)


def test_search_returns_titles_from_one_repository(monkeypatch: pytest.MonkeyPatch) -> None:
    asked = []
    day = datetime(2020, 5, 1, tzinfo=UTC)
    records = [
        Result("commit", "pallets/flask", "abc1234567", day, "Start faster\n\nDetails", 0.5),
        Result("pull request", "pallets/flask", "7", day, "Faster start", 0.4),
    ]
    code = [CodeResult("pallets/flask", "app.py", "run()", 1, 9, "code", 0.5)]
    monkeypatch.setattr(tools, "search", lambda q, **options: asked.append(options) or records)
    monkeypatch.setattr(tools, "search_code", lambda q, **options: asked.append(options) or code)

    assert tools.search_index(REPO, "faster start") == (
        "commit abc12345, 2020-05-01: Start faster\n"
        "PR 7, 2020-05-01: Faster start\n"
        "code app.py, lines 1-9: run()"
    )
    assert [options["repo"] for options in asked] == ["pallets/flask", "pallets/flask"]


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


def test_links_lead_back_from_an_issue(conn: psycopg.Connection) -> None:
    assert tools.follow_links(REPO, "issue 5", 1) == (
        "PR 7, merged 2020-06-02: Faster start [PR 7 closes issue 5]\n"
        "commit abc111, 2020-05-01: Start faster [commit abc111 mentions issue 5]"
    )


def test_links_of_a_commit_show_the_state_of_the_issue(conn: psycopg.Connection) -> None:
    assert tools.follow_links(REPO, "commit abc", 1).splitlines() == [
        "PR 7, merged 2020-06-02: Faster start [commit abc111 part of PR 7]",
        "issue 5, opened 2020-04-01, closed: Slow start [commit abc111 mentions issue 5]",
        "file README.md [commit abc111 changes file README.md]",
        "file src/app.py [commit abc111 changes file src/app.py]",
    ]


def test_links_show_that_a_pull_request_was_not_accepted(conn: psycopg.Connection) -> None:
    conn.execute("UPDATE pull_requests SET merged_at = NULL WHERE repo_id = 1")

    first = tools.follow_links(REPO, "issue 5", 1).splitlines()[0]

    assert first.startswith("PR 7, opened 2020-05-01, closed without merging: Faster start")


def test_long_list_of_links_says_that_it_is_not_complete(
    conn: psycopg.Connection, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tools, "MAX_RELATED", 1)

    lines = tools.follow_links(REPO, "issue 5", 1).splitlines()

    assert lines[1:] == ["(only 1 of 2 records are shown)"]


def test_record_without_links_is_explained(conn: psycopg.Connection) -> None:
    assert tools.follow_links(REPO, "PR 404", 1).startswith("Nothing is linked to PR 404")
    assert tools.follow_links(REPO, "commit fff", 1) == "There is no single commit fff"


@pytest.mark.parametrize("record", ["1135", "file app.py", "issue"])
def test_unclear_record_is_a_mistake_of_the_model(record: str) -> None:
    with pytest.raises(ValueError, match="must look like"):
        tools.follow_links(REPO, record, 1)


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
