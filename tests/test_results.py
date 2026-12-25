import subprocess
from pathlib import Path

import pytest

from archaeologist.results import add_row, get_version


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """A repository with one commit that has a program and a table of results."""

    def git(*args: str) -> None:
        user = ["-c", "user.name=Test", "-c", "user.email=test@example.com"]
        subprocess.run(["git", "-C", str(tmp_path), *user, *args], check=True, capture_output=True)

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "prompt.md").write_text("Old rule")
    (tmp_path / "results.md").write_text("")
    git("init")
    git("add", ".")
    git("commit", "-m", "First")
    return tmp_path


def test_committed_code_has_a_clean_version(repo):
    version = get_version(repo, "src")

    assert len(version) >= 7
    assert not version.endswith("+")


def test_uncommitted_change_is_marked(repo):
    clean = get_version(repo, "src")
    (repo / "src" / "prompt.md").write_text("New rule")

    assert get_version(repo, "src") == f"{clean}+"


def test_new_file_is_marked(repo):
    (repo / "src" / "new.py").write_text("")

    assert get_version(repo, "src").endswith("+")


def test_change_outside_the_paths_does_not_matter(repo):
    (repo / "results.md").write_text("A new row")

    assert not get_version(repo, "src").endswith("+")


def test_rows_are_added_to_the_end(tmp_path):
    file = tmp_path / "results.md"

    add_row(file, {"Date": "2026-01-01", "Correct": "27 of 30"})
    add_row(file, {"Date": "2026-01-02", "Correct": "28 of 30"})

    assert file.read_text().splitlines() == [
        "| Date | Correct |",
        "| --- | --- |",
        "| 2026-01-01 | 27 of 30 |",
        "| 2026-01-02 | 28 of 30 |",
    ]


def test_other_columns_are_an_error(tmp_path):
    file = tmp_path / "results.md"
    add_row(file, {"Date": "2026-01-01"})

    with pytest.raises(ValueError, match="columns"):
        add_row(file, {"Day": "2026-01-02"})
