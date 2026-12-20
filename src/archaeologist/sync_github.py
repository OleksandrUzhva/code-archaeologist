"""Save pull requests, issues and discussions to the database."""

from collections.abc import Iterable, Iterator

import httpx2
import psycopg

from archaeologist import github

# Unlike a commit, these can change on GitHub, so a known row is updated and not skipped.
SAVE_ISSUE = """
    INSERT INTO issues (repo_id, number, title, body, author, state, created_at, closed_at)
    VALUES (%(repo_id)s, %(number)s, %(title)s, %(body)s, %(author)s, %(state)s,
            %(created_at)s, %(closed_at)s)
    ON CONFLICT (repo_id, number) DO UPDATE SET
        title = EXCLUDED.title, body = EXCLUDED.body, author = EXCLUDED.author,
        state = EXCLUDED.state, closed_at = EXCLUDED.closed_at
"""
SAVE_PULL_REQUEST = """
    INSERT INTO pull_requests (repo_id, number, title, body, author, state, created_at, merged_at)
    VALUES (%(repo_id)s, %(number)s, %(title)s, %(body)s, %(author)s, %(state)s,
            %(created_at)s, %(merged_at)s)
    ON CONFLICT (repo_id, number) DO UPDATE SET
        title = EXCLUDED.title, body = EXCLUDED.body, author = EXCLUDED.author,
        state = EXCLUDED.state, merged_at = EXCLUDED.merged_at
"""
SAVE_COMMENT = """
    INSERT INTO comments (kind, id, repo_id, number, author, body, created_at)
    VALUES (%(kind)s, %(id)s, %(repo_id)s, %(number)s, %(author)s, %(body)s, %(created_at)s)
    ON CONFLICT (kind, id) DO UPDATE SET author = EXCLUDED.author, body = EXCLUDED.body
"""


def sync_github(
    conn: psycopg.Connection, client: httpx2.Client, repo_id: int, name: str
) -> dict[str, int]:
    """Save everything page by page and return how many items of each kind were saved."""
    counts = save_issues(conn, repo_id, github.read_issues(client, name))
    listed = known_numbers(conn, repo_id)
    pages_by_kind = {
        "discussion": github.read_comments(client, name, "discussion"),
        "code": github.read_comments(client, name, "code"),
        "review": github.read_reviews(client, name),
    }
    skipped_total = 0
    for kind, pages in pages_by_kind.items():
        pages = add_missing_targets(conn, client, repo_id, name, pages)
        saved, skipped = save_comments(conn, repo_id, kind, pages)
        counts[f"{kind} comments"] = saved
        skipped_total += skipped
    counts["issues and pull requests missing from the list"] = len(
        known_numbers(conn, repo_id) - listed
    )
    counts["skipped comments"] = skipped_total
    return counts


def add_missing_targets(
    conn: psycopg.Connection,
    client: httpx2.Client,
    repo_id: int,
    name: str,
    pages: Iterable[list[dict]],
) -> Iterator[list[dict]]:
    """Before a page of comments is saved, load what they belong to if it is not known yet.

    GitHub leaves some items out of the list, for example those of deleted accounts,
    but still returns them by number.
    """
    checked = known_numbers(conn, repo_id)
    for page in pages:
        for number in sorted({get_number(item) for item in page if has_text(item)} - checked):
            checked.add(number)
            issue = github.read_issue(client, name, number)
            if issue:
                save_issues(conn, repo_id, [[issue]])
        yield page


def save_issues(
    conn: psycopg.Connection, repo_id: int, pages: Iterable[list[dict]]
) -> dict[str, int]:
    """Put issues and pull requests, which come in one list, into their own tables."""
    counts = {"issues": 0, "pull requests": 0}
    for page in pages:
        issues, pulls = [], []
        for item in page:
            row = {
                "repo_id": repo_id,
                "number": item["number"],
                "title": clean(item["title"]),
                "body": clean(item["body"]),
                "author": get_author(item),
                "state": item["state"],
                "created_at": item["created_at"],
            }
            if "pull_request" in item:
                pulls.append(row | {"merged_at": item["pull_request"]["merged_at"]})
            else:
                issues.append(row | {"closed_at": item["closed_at"]})
        save_page(conn, SAVE_ISSUE, issues)
        save_page(conn, SAVE_PULL_REQUEST, pulls)
        counts["issues"] += len(issues)
        counts["pull requests"] += len(pulls)
    return counts


def save_comments(
    conn: psycopg.Connection,
    repo_id: int,
    kind: str,
    pages: Iterable[list[dict]],
) -> tuple[int, int]:
    """Save the comments and return how many were saved and how many have no known target."""
    saved = skipped = 0
    for page in pages:
        numbers = known_numbers(conn, repo_id)
        rows = []
        for item in page:
            if not has_text(item):
                continue
            number = get_number(item)
            # The database cannot check this link, see docs/schema.md.
            if number not in numbers:
                skipped += 1
                continue
            rows.append(
                {
                    "kind": kind,
                    "id": item["id"],
                    "repo_id": repo_id,
                    "number": number,
                    "author": get_author(item),
                    "body": clean(item["body"]),
                    "created_at": item["submitted_at" if kind == "review" else "created_at"],
                }
            )
        save_page(conn, SAVE_COMMENT, rows)
        saved += len(rows)
    return saved, skipped


def save_page(conn: psycopg.Connection, command: str, rows: list[dict]) -> None:
    """Save all rows or none. Saved pages stay even if a later page fails."""
    with conn.transaction(), conn.cursor() as cursor:
        cursor.executemany(command, rows)


def known_numbers(conn: psycopg.Connection, repo_id: int) -> set[int]:
    rows = conn.execute(
        "SELECT number FROM issues WHERE repo_id = %(id)s"
        " UNION SELECT number FROM pull_requests WHERE repo_id = %(id)s",
        {"id": repo_id},
    )
    return {number for (number,) in rows}


def has_text(item: dict) -> bool:
    """Most reviews are approvals without words, they explain nothing."""
    return bool(item["body"])


def get_number(item: dict) -> int:
    """Find which pull request or issue a comment belongs to."""
    if "number" in item:
        return item["number"]
    # The address ends with the number: https://api.github.com/repos/pallets/flask/issues/4
    url = item.get("issue_url") or item["pull_request_url"]
    return int(url.rsplit("/", maxsplit=1)[1])


def get_author(item: dict) -> str | None:
    """Return the login. REST shows deleted accounts as ghost, GraphQL returns nothing."""
    login = item["user"]["login"] if item["user"] else None
    return None if login == "ghost" else login


def clean(text: str | None) -> str | None:
    """Replace the characters that PostgreSQL cannot store."""
    if text is None:
        return None
    return text.encode("utf-8", errors="replace").decode("utf-8").replace("\0", "\ufffd")
