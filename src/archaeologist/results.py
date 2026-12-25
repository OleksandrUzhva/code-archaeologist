"""Keep the results of every evaluation next to the version of the code that gave them."""

import subprocess
from pathlib import Path


def get_version(repo: str | Path, *paths: str) -> str:
    """Return the short hash of the last commit.

    A plus at the end means that these paths have changes that are not committed: the commit alone
    does not give the same results.
    """
    commit = run_git(repo, "rev-parse", "--short", "HEAD")
    changes = run_git(repo, "status", "--porcelain", "--", *paths)
    return f"{commit}+" if changes else commit


def run_git(repo: str | Path, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(repo), *args], capture_output=True, encoding="utf-8", check=True
    )
    return result.stdout.strip()


def add_row(file: Path, row: dict[str, str]) -> None:
    """Add a row to the end of a Markdown table, the older rows never change."""
    header = format_row(list(row))
    if not file.exists():
        file.write_text(f"{header}\n{format_row(['---'] * len(row))}\n", encoding="utf-8")
    elif header not in file.read_text(encoding="utf-8").splitlines():
        raise ValueError(f"The columns of {file} are different from the new ones")
    with file.open("a", encoding="utf-8") as table:
        table.write(format_row(list(row.values())) + "\n")


def format_row(cells: list[str]) -> str:
    return f"| {' | '.join(cells)} |"
