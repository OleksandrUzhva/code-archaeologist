"""Save pull requests, issues and discussions to the database."""

from collections.abc import Iterable, Iterator
from datetime import UTC, datetime, timedelta

import httpx2
import psycopg

from archaeologist import github
from archaeologist.links import known_numbers, save_pull_commits

# A quick run does not notice what was deleted on GitHub, so everything is loaded again weekly.
FULL_SYNC_INTERVAL = timedelta(days=7)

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
    conn: psycopg.Connection, client: httpx2.Client, repo_id: int, name: str, full: bool = False
) -> dict[str, int]:
    """Save what changed since the last run, or everything, and return the number of items."""
    # Remember the start, not the end: changes made during the run must get into the next one.
    started_at = github.get_server_time(client)
    since = None if full else get_last_sync(conn, repo_id, started_at)
    print(f"GitHub: changes since {since:%Y-%m-%d %H:%M %Z}" if since else "GitHub: full sync")

    listed: set[int] = set()
    issue_pages = remember(github.read_issues(client, name, since), "number", listed)
    counts = save_issues(conn, repo_id, issue_pages)

    # A full run checks even the saved items that are not in the list.
    known = known_numbers(conn, repo_id) if since else set(listed)
    before = len(known)
    pages_by_kind = {
        "discussion": github.read_comments(client, name, "discussion", since),
        "code": github.read_comments(client, name, "code", since),
        "review": github.read_reviews(client, name, since),
    }
    received: dict[str, set[int]] = {kind: set() for kind in pages_by_kind}
    skipped_total = 0
    for kind, pages in pages_by_kind.items():
        pages = remember(pages, "id", received[kind])
        pages = add_missing_targets(conn, client, repo_id, name, pages, known)
        saved, skipped = save_comments(conn, repo_id, kind, pages)
        counts[f"{kind} comments"] = saved
        skipped_total += skipped
    counts["issues and pull requests missing from the list"] = len(known) - before
    counts["skipped comments"] = skipped_total
    counts["commits in pull requests"] = save_pull_commits(conn, client, repo_id, name, since)

    # The run gets here only if everything was received.
    with conn.transaction():
        if since is None:
            counts["deleted items"] = delete_missing(conn, repo_id, known, received)
        conn.execute(
            """
            UPDATE repositories SET
                github_synced_at = %(started_at)s,
                github_full_sync_at =
                    CASE WHEN %(full)s THEN %(started_at)s ELSE github_full_sync_at END
            WHERE id = %(id)s
            """,
            {"started_at": started_at, "full": since is None, "id": repo_id},
        )
    return counts


def get_last_sync(conn: psycopg.Connection, repo_id: int, now: datetime) -> datetime | None:
    """Return the time of the last run, or None if it is time to load everything again."""
    row = conn.execute(
        "SELECT github_synced_at, github_full_sync_at FROM repositories WHERE id = %s", [repo_id]
    ).fetchone()
    assert row is not None  # the caller has just added it
    synced_at, full_sync_at = row
    if full_sync_at is None or now - full_sync_at >= FULL_SYNC_INTERVAL:
        return None
    return synced_at.astimezone(UTC)


def remember(pages: Iterable[list[dict]], key: str, seen: set[int]) -> Iterator[list[dict]]:
    """Pass the pages on and collect the keys of all items."""
    for page in pages:
        seen.update(item[key] for item in page)
        yield page


def delete_missing(
    conn: psycopg.Connection, repo_id: int, numbers: set[int], comments: dict[str, set[int]]
) -> int:
    """Delete what GitHub no longer has. Call it only after everything was received."""
    deleted = 0
    for kind, ids in comments.items():
        deleted += conn.execute(
            "DELETE FROM comments WHERE repo_id = %s AND kind = %s AND NOT id = ANY(%s)",
            [repo_id, kind, list(ids)],
        ).rowcount
    for table in ("issues", "pull_requests"):
        deleted += conn.execute(
            f"DELETE FROM {table} WHERE repo_id = %s AND NOT number = ANY(%s)",
            [repo_id, list(numbers)],
        ).rowcount
    return deleted


def add_missing_targets(
    conn: psycopg.Connection,
    client: httpx2.Client,
    repo_id: int,
    name: str,
    pages: Iterable[list[dict]],
    known: set[int],
) -> Iterator[list[dict]]:
    """Before a page of comments is saved, load what they belong to if it is not known yet.

    GitHub leaves some items out of the list, for example those of deleted accounts,
    but still returns them by number. The loaded numbers are added to the known ones.
    """
    checked = set(known)
    for page in pages:
        for number in sorted({get_number(item) for item in page if has_text(item)} - checked):
            checked.add(number)
            issue = github.read_issue(client, name, number)
            if issue:
                save_issues(conn, repo_id, [[issue]])
                known.add(number)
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
