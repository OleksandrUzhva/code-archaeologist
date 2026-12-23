"""Read the history of a local git repository."""

import re
import subprocess
import tempfile
from collections.abc import Iterable, Iterator
from datetime import datetime

from pydantic import BaseModel

# Every commit starts with five values, each surrounded by zero bytes:
# hash, author, date of the change, date of the commit, message.
# A line of a diff never starts with a zero byte, so the next commit is easy to notice.
COMMIT_FORMAT = "%x00%H%x00%an%x00%aI%x00%cI%x00%B%x00"
HEADER_ZEROS = 6

# Explicit options make the output independent of the personal git settings of the user.
LOG_COMMAND = [
    "-c",
    "core.quotePath=false",
    "-c",
    "log.showRoot=true",
    "log",
    f"--format={COMMIT_FORMAT}",
    "--encoding=UTF-8",
    "--numstat",
    "--patch",
    "--no-diff-merges",  # the changes of a merge are already in the commits it joins
    "--no-renames",  # a renamed file is stored as a deleted one and a new one
    "--no-color",
    "--no-ext-diff",
    "--no-textconv",
    "--no-show-signature",
    "--submodule=short",
    "--src-prefix=a/",
    "--dst-prefix=b/",
    "--no-walk=unsorted",  # only the listed commits, not their parents
    "--stdin",
]


class FileChange(BaseModel):
    path: str
    # Binary files have no lines, so these three are empty for them.
    added: int | None
    deleted: int | None
    diff: str | None


class Commit(BaseModel):
    sha: str
    author: str
    authored_at: datetime
    committed_at: datetime
    message: str
    files: list[FileChange]


def list_commits(repo: str) -> list[str]:
    """Return the hashes of all commits of the current branch, the newest first."""
    result = subprocess.run(
        ["git", "-C", repo, "rev-list", "HEAD", "--"],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        raise ValueError(f"Git cannot read the history: {result.stderr.strip()}")
    return result.stdout.split()


def read_commits(repo: str, shas: list[str]) -> Iterator[Commit]:
    """Yield the given commits one by one."""
    if not shas:
        return
    with tempfile.TemporaryFile() as hashes, tempfile.TemporaryFile() as errors:
        hashes.write("\n".join(shas).encode())
        hashes.seek(0)
        command = ["git", "-C", repo, *LOG_COMMAND]
        with subprocess.Popen(
            command, stdin=hashes, stdout=subprocess.PIPE, stderr=errors
        ) as process:
            yield from parse_log(process.stdout)
        if process.returncode != 0:
            errors.seek(0)
            message = errors.read().decode("utf-8", errors="replace").strip()
            raise ValueError(f"Git cannot read the history: {message}")


def parse_log(lines: Iterable[bytes]) -> Iterator[Commit]:
    """Split the output of git log into commits."""
    header = b""
    body: list[str] = []
    for line in lines:
        if header.count(b"\0") < HEADER_ZEROS:
            header += line
        elif line.startswith(b"\0"):
            yield build_commit(header, body)
            header, body = line, []
        else:
            body.append(to_text(line))
    if header:
        yield build_commit(header, body)


def build_commit(header: bytes, body: list[str]) -> Commit:
    _, sha, author, authored_at, committed_at, message, _ = header.split(b"\0")
    return Commit(
        sha=to_text(sha),
        author=to_text(author),
        authored_at=to_text(authored_at),
        committed_at=to_text(committed_at),
        message=to_text(message).strip(),
        files=parse_files(body),
    )


def parse_files(body: list[str]) -> list[FileChange]:
    """Combine the two parts of the body: the table of files and the diffs in the same order."""
    table = []
    diffs: dict[str, str] = {}
    current = None
    for line in body:
        if line.startswith("diff --git "):
            # A file that became a link has two diffs with the same first line: keep them together.
            current = line
            diffs.setdefault(current, "")
        if current:
            diffs[current] += line
        elif line.strip():
            table.append(line.rstrip("\n").split("\t", maxsplit=2))

    # strict=True stops the program if git printed something unexpected and the parts differ.
    return [
        FileChange(path=path, added=None, deleted=None, diff=None)
        if added == "-"
        else FileChange(path=path, added=added, deleted=deleted, diff=diff)
        for (added, deleted, path), diff in zip(table, diffs.values(), strict=True)
    ]


def to_text(raw: bytes) -> str:
    """Decode the output of git. PostgreSQL cannot store zero characters, so replace them."""
    return raw.decode("utf-8", errors="replace").replace("\0", "\ufffd")


def repository_name(repo: str) -> str:
    """Return the owner and the name on GitHub, such as pallets/flask."""
    result = subprocess.run(
        ["git", "-C", repo, "remote", "get-url", "origin"],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        raise ValueError(f"Git cannot find the origin of {repo}: {result.stderr.strip()}")
    match = re.search(r"github\.com[:/]([^/]+/[^/]+?)(\.git)?/?$", result.stdout.strip())
    if not match:
        raise ValueError(f"The origin of {repo} is not a GitHub repository")
    return match[1]


def read_files(repo: str, suffix: str) -> Iterator[tuple[str, str]]:
    """Yield the path and the text of every file with this ending in the last commit."""
    listing = run_git(repo, ["ls-tree", "-r", "-z", "HEAD"])
    files = []
    for entry in listing.split(b"\0")[:-1]:
        details, path = to_text(entry).split("\t", maxsplit=1)
        mode, _, blob = details.split()
        # A link has the path of another file instead of a text.
        if path.endswith(suffix) and mode != "120000":
            files.append((path, blob))

    # One git process for all files is much faster than one per file.
    output = run_git(
        repo, ["cat-file", "--batch"], "".join(f"{blob}\n" for _, blob in files).encode()
    )
    position = 0
    for path, _ in files:
        # Every text comes after a line with its hash, type and size, and ends with a new line.
        header_end = output.index(b"\n", position)
        size = int(output[position:header_end].split()[2])
        start = header_end + 1
        yield path, to_text(output[start : start + size])
        position = start + size + 1


def run_git(repo: str, arguments: list[str], text: bytes = b"") -> bytes:
    result = subprocess.run(["git", "-C", repo, *arguments], input=text, capture_output=True)
    if result.returncode != 0:
        raise ValueError(f"Git cannot read the files: {to_text(result.stderr).strip()}")
    return result.stdout
