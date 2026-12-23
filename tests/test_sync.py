import os
import subprocess
from pathlib import Path

import httpx2
import psycopg
import pytest

from archaeologist import cli, github, sync
from archaeologist.git_history import (
    Commit,
    FileChange,
    list_commits,
    read_commits,
    read_files,
    repository_name,
)


def git(repo: Path, *args: str) -> None:
    """Run git without the personal settings of whoever runs the tests."""
    settings = {
        "GIT_CONFIG_GLOBAL": os.devnull,
        "GIT_CONFIG_NOSYSTEM": "1",
        "GIT_AUTHOR_NAME": "Anna",
        "GIT_AUTHOR_EMAIL": "anna@example.com",
        "GIT_AUTHOR_DATE": "2026-02-27T10:00:00+02:00",
        "GIT_COMMITTER_NAME": "Ivan",
        "GIT_COMMITTER_EMAIL": "ivan@example.com",
        "GIT_COMMITTER_DATE": "2026-03-02T12:00:00+00:00",
    }
    subprocess.run(["git", "-C", repo, *args], check=True, env=os.environ | settings)


def commit_all(repo: Path, message: str) -> None:
    git(repo, "add", "--all")
    git(repo, "commit", "--quiet", "-m", message)


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Create a repository with one commit."""
    git(tmp_path, "init", "--quiet", "--initial-branch=main")
    git(tmp_path, "remote", "add", "origin", "https://github.com/example/shop.git")
    (tmp_path / "app.py").write_text("print('hi')\n")
    commit_all(tmp_path, "Add app\n\nIt says hi. See #46")
    return tmp_path


def read_history(repo: Path) -> list[Commit]:
    return list(read_commits(str(repo), list_commits(str(repo))))


def newest(repo: Path) -> Commit:
    return read_history(repo)[0]


def test_commit_has_author_dates_message_and_diff(repo: Path) -> None:
    [commit] = read_history(repo)

    assert len(commit.sha) == 40
    assert commit.author == "Anna"
    assert commit.authored_at.isoformat() == "2026-02-27T10:00:00+02:00"
    assert commit.committed_at.isoformat() == "2026-03-02T12:00:00+00:00"
    assert commit.message == "Add app\n\nIt says hi. See #46"
    [file] = commit.files
    assert (file.path, file.added, file.deleted) == ("app.py", 1, 0)
    assert file.diff.startswith("diff --git a/app.py b/app.py\n")
    assert file.diff.endswith("+print('hi')\n")


def test_history_starts_with_the_newest_commit(repo: Path) -> None:
    (repo / "app.py").write_text("print('bye')\n")
    commit_all(repo, "Say bye")

    assert [c.message.splitlines()[0] for c in read_history(repo)] == ["Say bye", "Add app"]


def test_only_requested_commits_are_read(repo: Path) -> None:
    (repo / "app.py").write_text("print('bye')\n")
    commit_all(repo, "Say bye")
    newest_sha, _ = list_commits(str(repo))

    assert [c.sha for c in read_commits(str(repo), [newest_sha])] == [newest_sha]
    assert list(read_commits(str(repo), [])) == []


def test_every_file_gets_its_own_diff(repo: Path) -> None:
    (repo / "app.py").write_text("one\ntwo\n")
    (repo / "имя файла.txt").write_text("text\n")
    commit_all(repo, "Change two files")

    files = {file.path: file for file in newest(repo).files}

    assert files.keys() == {"app.py", "имя файла.txt"}
    assert (files["app.py"].added, files["app.py"].deleted) == (2, 1)
    assert "+two" in files["app.py"].diff
    assert "+text" in files["имя файла.txt"].diff
    assert "+text" not in files["app.py"].diff


def test_text_that_looks_like_git_output_does_not_break_parsing(repo: Path) -> None:
    (repo / "notes.txt").write_text("diff --git a/x b/x\n\n1\t2\tfake.py\n")
    commit_all(repo, "Add notes\n\ndiff --git a/y b/y\n3\t4\tfake.py")

    commit = newest(repo)

    assert commit.message.endswith("diff --git a/y b/y\n3\t4\tfake.py")
    assert [file.path for file in commit.files] == ["notes.txt"]


def test_binary_file_has_no_lines_and_no_diff(repo: Path) -> None:
    (repo / "logo.png").write_bytes(b"\x89PNG\0\0")
    commit_all(repo, "Add logo")

    assert newest(repo).files == [FileChange(path="logo.png", added=None, deleted=None, diff=None)]


def test_renamed_file_is_deleted_and_added(repo: Path) -> None:
    git(repo, "mv", "app.py", "main.py")
    commit_all(repo, "Rename app")

    files = [(file.path, file.added, file.deleted) for file in newest(repo).files]

    assert files == [("app.py", 0, 1), ("main.py", 1, 0)]


def test_file_replaced_by_link_is_one_change(repo: Path) -> None:
    (repo / "app.py").unlink()
    (repo / "app.py").symlink_to("other.py")
    commit_all(repo, "Replace file with link")

    [file] = newest(repo).files

    assert "deleted file mode" in file.diff
    assert "new file mode" in file.diff


def test_merge_has_no_files(repo: Path) -> None:
    git(repo, "switch", "--quiet", "-c", "feature")
    (repo / "feature.py").write_text("x = 1\n")
    commit_all(repo, "Add feature")
    git(repo, "switch", "--quiet", "main")
    git(repo, "merge", "--quiet", "--no-ff", "-m", "Merge feature", "feature")

    commits = {commit.message.splitlines()[0]: commit for commit in read_history(repo)}

    assert commits["Merge feature"].files == []
    assert [file.path for file in commits["Add feature"].files] == ["feature.py"]


def test_folder_without_repository_gives_clear_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Git cannot read the history: .*not a git repository"):
        read_history(tmp_path)


@pytest.mark.parametrize(
    "url",
    [
        "https://github.com/example/my.shop.git",
        "https://github.com/example/my.shop",
        "git@github.com:example/my.shop.git",
    ],
)
def test_repository_name_comes_from_origin(repo: Path, url: str) -> None:
    git(repo, "remote", "set-url", "origin", url)

    assert repository_name(str(repo)) == "example/my.shop"


def test_origin_outside_github_is_rejected(repo: Path) -> None:
    git(repo, "remote", "set-url", "origin", "https://example.com/example/shop.git")

    with pytest.raises(ValueError, match="not a GitHub repository"):
        repository_name(str(repo))


def count(conn: psycopg.Connection, table: str) -> int:
    return conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def test_second_sync_adds_only_new_commits(
    repo: Path, migrated_database: psycopg.Connection, capsys: pytest.CaptureFixture[str]
) -> None:
    conn = migrated_database
    sync.sync(str(repo))
    assert "Commits added: 1, already saved: 0" in capsys.readouterr().out
    sync.sync(str(repo))
    assert "Commits added: 0, already saved: 1" in capsys.readouterr().out

    (repo / "new.py").write_text("x = 1\n")
    commit_all(repo, "Add new file")
    sync.sync(str(repo))
    assert "Commits added: 1, already saved: 1" in capsys.readouterr().out

    assert count(conn, "repositories") == 1
    assert count(conn, "commits") == 2
    rows = conn.execute("SELECT path, added, deleted FROM files_changed ORDER BY path").fetchall()
    assert rows == [("app.py", 1, 0), ("new.py", 1, 0)]


def test_commit_is_not_saved_without_its_files(
    repo: Path, migrated_database: psycopg.Connection
) -> None:
    conn = migrated_database
    conn.autocommit = True
    repo_id = sync.get_repo_id(conn, "example/shop")
    commit = newest(repo)
    broken = commit.model_copy(update={"files": commit.files * 2})  # the same file twice

    with pytest.raises(psycopg.errors.UniqueViolation):
        sync.save_commit(conn, repo_id, broken)
    assert count(conn, "commits") == 0

    assert sync.save_commit(conn, repo_id, commit)
    assert count(conn, "files_changed") == 1


def test_github_is_used_only_with_a_token(
    monkeypatch: pytest.MonkeyPatch,
    repo: Path,
    migrated_database: psycopg.Connection,
    capsys: pytest.CaptureFixture[str],
) -> None:
    calls = []
    monkeypatch.setattr(
        sync, "sync_github", lambda conn, client, *args: calls.append(args) or {"issues": 5}
    )

    sync.sync(str(repo))
    assert calls == []
    assert "GITHUB_TOKEN is not set" in capsys.readouterr().out

    monkeypatch.setenv("GITHUB_TOKEN", "secret")
    sync.sync(str(repo))
    assert calls == [(1, "example/shop", False)]
    assert "GitHub issues: 5" in capsys.readouterr().out


def test_sync_command_explains_missing_tables(
    monkeypatch: pytest.MonkeyPatch, repo: Path, empty_database: None
) -> None:
    monkeypatch.setattr("sys.argv", ["archaeologist", "sync", str(repo)])

    with pytest.raises(SystemExit, match="alembic upgrade head"):
        cli.main()


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (github.RateLimitError("Ready at 12:00"), "limit is used up. Ready at 12:00. Saved data"),
        (httpx2.ConnectError("refused"), "GitHub is unavailable: refused"),
        (
            httpx2.HTTPStatusError(
                "long text", request=httpx2.Request("GET", "/"), response=httpx2.Response(401)
            ),
            "status 401. Check GITHUB_TOKEN",
        ),
    ],
)
def test_sync_command_explains_github_failures(
    monkeypatch: pytest.MonkeyPatch, error: Exception, message: str
) -> None:
    def fail(repo: str, full: bool) -> None:
        raise error

    monkeypatch.setattr("sys.argv", ["archaeologist", "sync", "/code"])
    monkeypatch.setattr(cli, "sync", fail)

    with pytest.raises(SystemExit, match=message):
        cli.main()


def test_files_are_read_from_the_last_commit(repo: Path) -> None:
    (repo / "папка").mkdir()
    (repo / "папка" / "empty.py").write_text("")
    (repo / "папка" / "last.py").write_text("x = 1\n\ny = 2")
    (repo / "notes.txt").write_text("not code\n")
    (repo / "link.py").symlink_to("app.py")
    commit_all(repo, "Add files")
    (repo / "app.py").write_text("not committed\n")

    assert list(read_files(str(repo), ".py")) == [
        ("app.py", "print('hi')\n"),
        ("папка/empty.py", ""),
        ("папка/last.py", "x = 1\n\ny = 2"),
    ]


def test_sync_saves_the_code(repo: Path, migrated_database: psycopg.Connection) -> None:
    sync.sync(str(repo))

    row = migrated_database.execute("SELECT path, start_line, content FROM code_chunks").fetchone()
    assert row == ("app.py", 1, "print('hi')")
