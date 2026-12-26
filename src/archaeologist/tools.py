"""Tools of the agent: what the model is told about them and what they really do."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

import psycopg

from archaeologist import db
from archaeologist.context import format_state
from archaeologist.git_history import run_git, to_text

# Some discussions have more than 25 000 characters, and all results stay in the conversation.
MAX_BODY_CHARS = 1500
MAX_TALK_CHARS = 1500
MAX_FILES = 20

FIND_COMMIT = """
    SELECT c.sha, c.author, c.authored_at, c.message
    FROM commits c JOIN repositories r ON r.id = c.repo_id
    WHERE r.name = %s AND starts_with(c.sha, %s) LIMIT 2
"""
FIND_FILES = """
    SELECT f.path FROM files_changed f JOIN repositories r ON r.id = f.repo_id
    WHERE r.name = %s AND f.commit_sha = %s ORDER BY f.path
"""
FIND_PULL_REQUEST = """
    SELECT p.title, coalesce(p.body, ''), p.state, p.created_at, p.merged_at
    FROM pull_requests p JOIN repositories r ON r.id = p.repo_id
    WHERE r.name = %s AND p.number = %s
"""
FIND_ISSUE = """
    SELECT i.title, coalesce(i.body, ''), i.state, i.created_at
    FROM issues i JOIN repositories r ON r.id = i.repo_id
    WHERE r.name = %s AND i.number = %s
"""
FIND_COMMENTS = """
    SELECT coalesce(c.author, 'unknown'), c.body
    FROM comments c JOIN repositories r ON r.id = c.repo_id
    WHERE r.name = %s AND c.number = %s AND c.body <> '' ORDER BY c.created_at, c.id
"""
# A number belongs either to an issue or to a pull request, the model has to know which one.
FIND_LINKS = """
    SELECT l.kind, l.target_number, p.number IS NOT NULL
    FROM links l
    JOIN repositories r ON r.id = l.repo_id
    LEFT JOIN pull_requests p ON p.repo_id = l.repo_id AND p.number = l.target_number
    WHERE r.name = %s AND l.source_kind = %s AND l.source_id = %s
    ORDER BY l.kind DESC, l.target_number
"""


@dataclass
class Repository:
    path: str  # the folder with the local copy, for git
    name: str  # the name on GitHub, such as pallets/flask, for the database


def get_blame(repo: Repository, file: str, line: int) -> str:
    """Return the last commit that changed this line, its author and date."""
    blame = run_git(repo.path, ["blame", "--porcelain", "-L", f"{line},{line}", "HEAD", "--", file])
    sha = to_text(blame).split()[0]
    commit = run_git(repo.path, ["log", "-1", "--no-show-signature", "--format=%h%n%an%n%at", sha])
    short_sha, author, seconds = to_text(commit).splitlines()
    # The database has dates in UTC, a date in the time zone of the author could differ by a day.
    date = datetime.fromtimestamp(int(seconds), UTC)
    return f"commit {short_sha}, author {author}, date {date:%Y-%m-%d}"


def get_commit(repo: Repository, sha: str) -> str:
    """Return the message of the commit, its files and the pull request it belongs to."""
    with db.connect() as conn:
        found = conn.execute(FIND_COMMIT, [repo.name, sha]).fetchall()
        if len(found) != 1:
            return f"There is no single commit {sha}"
        full_sha, author, date, message = found[0]
        files = [path for (path,) in conn.execute(FIND_FILES, [repo.name, full_sha])]
        links = describe_links(conn, repo, "commit", full_sha)
    shown = ", ".join(files[:MAX_FILES])
    if len(files) > MAX_FILES:
        shown += f" and {len(files) - MAX_FILES} more"
    return (
        f"commit {full_sha[:8]}, author {author}, date {date:%Y-%m-%d}\n"
        f"links: {links}\n"
        f"files: {shown or 'none'}\n"
        f"message: {cut(message, MAX_BODY_CHARS)}"
    )


def get_pr(repo: Repository, number: int) -> str:
    """Return the text of the pull request, its state, links and discussion."""
    with db.connect() as conn:
        found = conn.execute(FIND_PULL_REQUEST, [repo.name, number]).fetchone()
        if found is None:
            return f"There is no pull request {number}, it can be an issue"
        title, body, state, created_at, merged_at = found
        links = describe_links(conn, repo, "pull_request", str(number))
        talk = describe_talk(conn, repo, number)
    return (
        f"PR {number}, {format_state(state, created_at, merged_at)}\n"
        f"links: {links}\n"
        f"title: {title}\n"
        f"text: {cut(body, MAX_BODY_CHARS)}\n"
        f"discussion: {talk}"
    )


def get_issue(repo: Repository, number: int) -> str:
    """Return the text of the issue and its discussion."""
    with db.connect() as conn:
        found = conn.execute(FIND_ISSUE, [repo.name, number]).fetchone()
        if found is None:
            return f"There is no issue {number}, it can be a pull request"
        title, body, state, created_at = found
        talk = describe_talk(conn, repo, number)
    return (
        f"issue {number}, opened {created_at:%Y-%m-%d}, {state}\n"
        f"title: {title}\n"
        f"text: {cut(body, MAX_BODY_CHARS)}\n"
        f"discussion: {talk}"
    )


def describe_links(conn: psycopg.Connection, repo: Repository, kind: str, id_: str) -> str:
    """Name everything this record leads to, so that the model knows where to go next."""
    links = [
        f"{link.replace('_', ' ')} {'PR' if is_pull_request else 'issue'} {number}"
        for link, number, is_pull_request in conn.execute(FIND_LINKS, [repo.name, kind, id_])
    ]
    return ", ".join(links) or "none"


def describe_talk(conn: psycopg.Connection, repo: Repository, number: int) -> str:
    comments = conn.execute(FIND_COMMENTS, [repo.name, number])
    talk = "\n".join(f"{author}: {body.strip()}" for author, body in comments)
    return cut(talk, MAX_TALK_CHARS) or "none"


def cut(text: str, limit: int) -> str:
    """Shorten the text and say so, otherwise the model would think that it saw everything."""
    text = text.strip()
    if len(text) <= limit:
        return text
    return f"{text[:limit]}... (cut, {len(text)} characters in total)"


def describe_tool(name: str, description: str, **parameters: tuple[str, str]) -> dict:
    """Build the description for the model. A parameter is given as its type and its meaning."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {
                "type": "object",
                "properties": {
                    key: {"type": type_, "description": meaning}
                    for key, (type_, meaning) in parameters.items()
                },
                "required": list(parameters),
            },
        },
    }


# The model chooses a tool only by these texts, it does not see the code of the functions.
DESCRIPTIONS = [
    describe_tool(
        "get_blame",
        "Returns the last commit that changed a line of a file, its author and date. Use it first "
        "when the question is about a line: why it is written this way, who changed it or when.",
        file=("string", "Path from the root of the repository, such as src/flask/app.py"),
        line=("integer", "Number of the line, such as 42"),
    ),
    describe_tool(
        "get_commit",
        "Returns the message of a commit, the files it changed and the pull request it is part of. "
        "Use it when you know the hash of a commit.",
        sha=("string", "Hash of the commit or its beginning, such as 1a2b3c4d"),
    ),
    describe_tool(
        "get_pr",
        "Returns the text of a pull request, its state, its discussion and the issues it closes. "
        "Use it when you know the number of a pull request and need the reason of a change.",
        number=("integer", "Number of the pull request, such as 123"),
    ),
    describe_tool(
        "get_issue",
        "Returns the text of an issue and its discussion. An issue describes the problem, so it "
        "often has the reason that the commit and the pull request do not have.",
        number=("integer", "Number of the issue, such as 123"),
    ),
]
FUNCTIONS: dict[str, Callable[..., str]] = {
    "get_blame": get_blame,
    "get_commit": get_commit,
    "get_pr": get_pr,
    "get_issue": get_issue,
}
