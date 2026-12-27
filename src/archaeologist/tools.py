"""Tools of the agent: what the model is told about them and what they really do."""

from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime

import psycopg

from archaeologist import db
from archaeologist.context import format_state
from archaeologist.git_history import run_git, to_text
from archaeologist.graph import Node, find_related
from archaeologist.search import search, search_code

# Some discussions have more than 25 000 characters, and all results stay in the conversation.
MAX_BODY_CHARS = 1500
MAX_TALK_CHARS = 1500
MAX_FILES = 20
MAX_COMMITS = 20
MAX_LINES = 60
MAX_FOUND = 8
MAX_FOUND_CODE = 3
# Some pull requests have 250 commits.
MAX_RELATED = 20
MAX_TITLE_CHARS = 100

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
# Everything the model needs to choose a record without opening it.
FIND_TITLES = """
    SELECT 'commit', c.sha, split_part(c.message, E'\n', 1), NULL, c.authored_at, NULL
    FROM commits c JOIN repositories r ON r.id = c.repo_id
    WHERE r.name = %(repo)s AND c.sha = ANY(%(ids)s)
    UNION ALL
    SELECT 'pull_request', p.number::text, p.title, p.state, p.created_at, p.merged_at
    FROM pull_requests p JOIN repositories r ON r.id = p.repo_id
    WHERE r.name = %(repo)s AND p.number::text = ANY(%(ids)s)
    UNION ALL
    SELECT 'issue', i.number::text, i.title, i.state, i.created_at, NULL
    FROM issues i JOIN repositories r ON r.id = i.repo_id
    WHERE r.name = %(repo)s AND i.number::text = ANY(%(ids)s)
"""

# Personal git settings must not change the output.
LOG_OPTIONS = ["--no-show-signature", "--no-color"]


@dataclass
class Repository:
    path: str  # the folder with the local copy, for git
    name: str  # the name on GitHub, such as pallets/flask, for the database


def get_blame(repo: Repository, file: str, line: int) -> str:
    """Return the last commit that changed this line, its author and date."""
    blame = run_git(repo.path, ["blame", "--porcelain", "-L", f"{line},{line}", "HEAD", "--", file])
    sha = to_text(blame).split()[0]
    commit = run_git(repo.path, ["log", "-1", *LOG_OPTIONS, "--format=%h%n%an%n%at", sha])
    short_sha, author, seconds = to_text(commit).splitlines()
    return f"commit {short_sha}, author {author}, date {format_date(seconds)}"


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


def follow_links(repo: Repository, record: str, depth: int) -> str:
    """Return the records linked to this one in both directions, with titles but without texts."""
    word, _, id_ = record.strip().partition(" ")
    kinds = {"commit": "commit", "pr": "pull_request", "issue": "issue"}
    if word.lower() not in kinds or not id_:
        raise ValueError("record must look like: commit 1a2b3c4d, PR 123 or issue 123")
    kind = kinds[word.lower()]
    with db.connect() as conn:
        if kind == "commit":
            commits = conn.execute(FIND_COMMIT, [repo.name, id_]).fetchall()
            if len(commits) != 1:
                return f"There is no single commit {id_}"
            id_ = commits[0][0]
        found = find_related(conn, repo.name, kind, id_, depth)
        shown = found[:MAX_RELATED]
        rows = conn.execute(FIND_TITLES, {"repo": repo.name, "ids": [node.id for node in shown]})
        titles = {(row[0], row[1]): row[2:] for row in rows}
    if not found:
        return f"Nothing is linked to {record}, or there is no such record"
    lines = [describe_node(node, titles.get((node.kind, node.id))) for node in shown]
    if len(found) > len(shown):
        lines.append(f"(only {len(shown)} of {len(found)} records are shown)")
    return "\n".join(lines)


def get_file_history(repo: Repository, file: str) -> str:
    """Return the last commits that changed the file, also under its previous names."""
    log = run_git(
        repo.path,
        [
            "log",
            "--follow",
            f"--max-count={MAX_COMMITS + 1}",
            *LOG_OPTIONS,
            "--no-patch",
            "--format=%h%x00%at%x00%s",
            "HEAD",
            "--",
            file,
        ],
    )
    commits = [line.split("\0") for line in log.decode("utf-8", errors="replace").splitlines()]
    if not commits:
        return f"There are no commits with the file {file}"
    lines = [f"{sha} {format_date(date)} {title}" for sha, date, title in commits[:MAX_COMMITS]]
    if len(commits) > MAX_COMMITS:
        lines.append(f"(only the last {MAX_COMMITS} commits are shown, there are older ones)")
    return "\n".join(lines)


def read_file(repo: Repository, file: str, start: int, end: int) -> str:
    """Return numbered lines of the file from the last commit.

    Git reads only saved files of the repository, so the model cannot open anything else on the
    computer, such as a file with passwords.
    """
    text = to_text(run_git(repo.path, ["cat-file", "blob", f"HEAD:{file}"]))
    lines = text.splitlines()
    start = max(start, 1)
    last = min(end, start + MAX_LINES - 1, len(lines))
    shown = [f"{number}: {lines[number - 1]}" for number in range(start, last + 1)]
    return "\n".join([f"{file}, lines {start}-{last} of {len(lines)}", *shown])


def search_index(repo: Repository, query: str) -> str:
    """Return commits, pull requests and code that look like the query, only with their titles."""
    found = [
        f"{'PR' if record.kind == 'pull request' else 'commit'} "
        f"{record.id[:8]}, {record.date:%Y-%m-%d}: {record.title}"
        for record in search(query, way="both", limit=MAX_FOUND, repo=repo.name)
    ]
    found += [
        f"code {code.path}, lines {code.start_line}-{code.end_line}: "
        f"{code.signature or 'code outside functions'}"
        for code in search_code(query, way="both", limit=MAX_FOUND_CODE, repo=repo.name)
    ]
    return "\n".join(found) or "Nothing is found"


def format_date(seconds: str) -> str:
    """Turn the time from git into a date in UTC, as in the database.

    A date in the time zone of the author could differ by a day.
    """
    return f"{datetime.fromtimestamp(int(seconds), UTC):%Y-%m-%d}"


def describe_links(conn: psycopg.Connection, repo: Repository, kind: str, id_: str) -> str:
    """Name everything this record leads to, so that the model knows where to go next."""
    links = [
        f"{link.replace('_', ' ')} {'PR' if is_pull_request else 'issue'} {number}"
        for link, number, is_pull_request in conn.execute(FIND_LINKS, [repo.name, kind, id_])
    ]
    return ", ".join(links) or "none"


def describe_node(node: Node, details: tuple | None) -> str:
    """Name the record, its state and title, and the link that leads to it."""
    name = name_record(node.kind, node.id)
    ends = [name_record(node.previous_kind, node.previous_id), name]
    if node.is_back:
        ends.reverse()
    link = f"{ends[0]} {node.link.replace('_', ' ')} {ends[1]}"
    if details is None:  # a file has only its path
        return f"{name} [{link}]"
    title, state, created_at, merged_at = details
    if node.kind == "pull_request":
        when = format_state(state, created_at, merged_at)
    elif node.kind == "issue":
        when = f"opened {created_at:%Y-%m-%d}, {state}"
    else:
        when = f"{created_at:%Y-%m-%d}"
    return f"{name}, {when}: {title[:MAX_TITLE_CHARS]} [{link}]"


def name_record(kind: str, id_: str) -> str:
    """Name the record as the model has to name it in its next request."""
    if kind == "commit":
        return f"commit {id_[:8]}"
    return f"{'PR' if kind == 'pull_request' else kind} {id_}"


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
    describe_tool(
        "follow_links",
        "Returns commits, pull requests and issues linked to a record in both directions, only "
        "with titles, dates and states. Use it to find what came out of an issue or which other "
        "attempts there were. Then open the best results with the other tools. The word closes "
        "is what the author wanted: a pull request without merging did not change the project.",
        record=("string", "The record to start from: commit 1a2b3c4d, PR 123 or issue 123"),
        depth=("integer", "Number of steps from 1 to 3. Start with 1, more steps add noise"),
    ),
    describe_tool(
        "get_file_history",
        "Returns the last commits that changed a file: hash, date and title. Use it when the "
        "question is how a file changed over time, or when the last commit of a line only moved "
        "or formatted it and you need an older one.",
        file=("string", "Path from the root of the repository, such as src/flask/app.py"),
    ),
    describe_tool(
        "read_file",
        f"Returns lines of the current version of a file with their numbers, up to {MAX_LINES} at "
        "once. Use it to see the code around a line or to find the number of the line you need.",
        file=("string", "Path from the root of the repository, such as src/flask/app.py"),
        start=("integer", "Number of the first line, such as 40"),
        end=("integer", "Number of the last line, such as 80"),
    ),
    describe_tool(
        "search_index",
        "Searches commits, pull requests and code by meaning and by words, returns only titles. "
        "Use it when the question has no file with a line, no hash and no number. "
        "Then open the best results with the other tools.",
        query=("string", "What to look for, in English and in the terms of the project"),
    ),
]
FUNCTIONS: dict[str, Callable[..., str]] = {
    "get_blame": get_blame,
    "get_commit": get_commit,
    "get_pr": get_pr,
    "get_issue": get_issue,
    "follow_links": follow_links,
    "get_file_history": get_file_history,
    "read_file": read_file,
    "search_index": search_index,
}
