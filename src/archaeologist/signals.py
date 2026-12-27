"""Look at the whole history at once: files that change together, issues with many links."""

from dataclasses import dataclass

from archaeologist import db

LIMIT = 10

# A commit that formats a hundred files does not mean that all of them are related.
MAX_FILES = 20
# One or two common commits can be a coincidence.
MIN_TOGETHER = 3

FIND_CHANGED_TOGETHER = """
    WITH files AS (
        SELECT f.commit_sha, f.path, count(*) OVER (PARTITION BY f.commit_sha) AS size
        FROM files_changed f JOIN repositories r ON r.id = f.repo_id
        WHERE r.name = %(repo)s
    ),
    own AS (SELECT commit_sha FROM files WHERE path = %(path)s AND size <= %(max_files)s)
    SELECT f.path, count(*), (SELECT count(*) FROM own)
    FROM own JOIN files f ON f.commit_sha = own.commit_sha AND f.path <> %(path)s
    GROUP BY f.path HAVING count(*) >= %(min_together)s
    ORDER BY count(*) DESC, f.path
    LIMIT %(limit)s
"""

FIND_LINKED_ISSUES = """
    SELECT i.number, i.title,
           count(*) FILTER (WHERE l.source_kind = 'commit'),
           count(*) FILTER (WHERE l.source_kind = 'pull_request')
    FROM links l
    JOIN repositories r ON r.id = l.repo_id
    JOIN issues i ON i.repo_id = l.repo_id AND i.number = l.target_number
    WHERE r.name = %(repo)s
    GROUP BY i.number, i.title
    ORDER BY count(*) DESC, i.number DESC
    LIMIT %(limit)s
"""


@dataclass
class Companion:
    """A file that was changed in the same commits as the given one."""

    path: str
    together: int  # commits that changed both files
    total: int  # commits that changed the given file

    @property
    def share(self) -> float:
        """How often a change of the given file came with a change of this one."""
        return self.together / self.total


@dataclass
class LinkedIssue:
    number: int
    title: str
    commits: int
    pull_requests: int


def find_changed_together(repo: str, path: str, limit: int = LIMIT) -> list[Companion]:
    """Return the files that change most often in the same commits as this file."""
    values = {
        "repo": repo,
        "path": path,
        "max_files": MAX_FILES,
        "min_together": MIN_TOGETHER,
        "limit": limit,
    }
    with db.connect() as conn:
        return [Companion(*row) for row in conn.execute(FIND_CHANGED_TOGETHER, values)]


def find_linked_issues(repo: str, limit: int = LIMIT) -> list[LinkedIssue]:
    """Return the issues that most commits and pull requests refer to."""
    with db.connect() as conn:
        rows = conn.execute(FIND_LINKED_ISSUES, {"repo": repo, "limit": limit})
        return [LinkedIssue(*row) for row in rows]
