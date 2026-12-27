"""Find and save links from commits and pull requests to other pull requests and issues."""

import re
from datetime import datetime

import httpx2
import psycopg

from archaeologist import github

REFERENCE = re.compile(
    r"""
    # The words that close an issue on GitHub: fixes #45, Closes: #45
    (?:\b(?P<closes>close[sd]?|fix(?:e[sd])?|resolve[sd]?):?\s+)?
    (?:
        # The full address: https://github.com/pallets/flask/issues/45
        https://github\.com/(?P<url_repo>[\w.-]+/[\w.-]+)/(?:issues|pull)/(?P<url_number>[0-9]+)
        |
        # Another repository can stand before the number: pallets/werkzeug#45
        (?:(?<![\w./&-])(?P<repo>[\w.-]+/[\w.-]+)|(?<![\w/&]))
        \#(?P<number>[0-9]+)
    )
    (?!\w)  # 336699ff is a color, not a number
    # If the number is the text of a link, its address tells the repository:
    # <a href="https://github.com/pypa/build/issues/45">#45</a> or [#45](https://...)
    (?!`?(?:</a>|\]\())
    """,
    re.VERBOSE | re.IGNORECASE,
)

# A pull request from a fork can have the merges made inside the fork. Their numbers belong to the
# fork: "Merge pull request #1 from pallets/master" is not about issue 1 of the project itself.
# In a commit the same words are about a pull request of the project.
FORK_MERGE = re.compile(r"\bMerge pull request #[0-9]+ from\b", re.IGNORECASE)


def find_references(text: str, name: str) -> dict[int, str]:
    """Return the numbers that the text refers to in this repository, each with its kind."""
    found: dict[int, str] = {}
    for match in REFERENCE.finditer(text):
        repo = match["url_repo"] or match["repo"] or name
        if repo.lower() != name.lower():
            continue
        number = int(match["url_number"] or match["number"])
        # One text can mention and close the same issue, closing says more.
        if match["closes"] or number not in found:
            found[number] = "closes" if match["closes"] else "mentions"
    return found


def save_text_links(conn: psycopg.Connection, repo_id: int, name: str) -> dict[str, int]:
    """Find the links in the saved texts again and replace the previous ones.

    A text can be edited, so a link that is no longer there has to disappear.
    """
    texts = conn.execute(
        """
        SELECT 'commit', sha, message FROM commits WHERE repo_id = %(id)s
        UNION ALL
        SELECT 'pull_request', number::text, concat_ws(E'\n', title, body)
        FROM pull_requests WHERE repo_id = %(id)s
        """,
        {"id": repo_id},
    ).fetchall()
    known = known_numbers(conn, repo_id)
    counts = {"mentions": 0, "closes": 0}
    rows = []
    for source_kind, source_id, text in texts:
        if source_kind == "pull_request":
            text = FORK_MERGE.sub("", text)
        for number, kind in find_references(text, name).items():
            refers_to_itself = source_kind == "pull_request" and source_id == str(number)
            # An unknown number is something else, for example a color.
            if number in known and not refers_to_itself:
                rows.append((repo_id, source_kind, source_id, kind, number))
                counts[kind] += 1
    with conn.transaction(), conn.cursor() as cursor:
        cursor.execute(
            "DELETE FROM links WHERE repo_id = %s AND kind IN ('mentions', 'closes')", [repo_id]
        )
        cursor.executemany("INSERT INTO links VALUES (%s, %s, %s, %s, %s)", rows)
    return counts


def save_pull_commits(
    conn: psycopg.Connection,
    client: httpx2.Client,
    repo_id: int,
    name: str,
    since: datetime | None = None,
) -> int:
    """Save which commits belong to which pull request and return how many were received.

    The commit itself can be missing: it was squashed, or the local copy is behind GitHub.
    """
    known = known_numbers(conn, repo_id)
    rows = [
        (repo_id, item["sha"], item["number"])
        for page in github.read_pull_commits(client, name, since)
        for item in page
        if item["number"] in known
    ]
    with conn.transaction(), conn.cursor() as cursor:
        if since is None:  # everything was received, so the previous links are not needed
            cursor.execute("DELETE FROM links WHERE repo_id = %s AND kind = 'part_of'", [repo_id])
        cursor.executemany(
            "INSERT INTO links VALUES (%s, 'commit', %s, 'part_of', %s) ON CONFLICT DO NOTHING",
            rows,
        )
    return len(rows)


def known_numbers(conn: psycopg.Connection, repo_id: int) -> set[int]:
    """Return the numbers of all saved issues and pull requests."""
    rows = conn.execute(
        "SELECT number FROM issues WHERE repo_id = %(id)s"
        " UNION SELECT number FROM pull_requests WHERE repo_id = %(id)s",
        {"id": repo_id},
    )
    return {number for (number,) in rows}
