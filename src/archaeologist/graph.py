"""Walk over the links between commits, pull requests, issues and files."""

from dataclasses import dataclass

import psycopg

# With every step the number of records can grow many times.
MAX_DEPTH = 3

# The first part of WITH turns the tables into edges, the second one lets us read them both ways.
# In "walk" the lines before UNION are the start, the lines after it are repeated: each time they
# take the records found the last time and add their neighbours.
FIND_RELATED = """
    WITH RECURSIVE one_way AS (
        SELECT l.source_kind AS from_kind, l.source_id AS from_id,
               CASE WHEN p.number IS NULL THEN 'issue' ELSE 'pull_request' END AS to_kind,
               l.target_number::text AS to_id
        FROM links l
        JOIN repositories r ON r.id = l.repo_id
        LEFT JOIN pull_requests p ON p.repo_id = l.repo_id AND p.number = l.target_number
        WHERE r.name = %(repo)s
          -- GitHub also names commits that are not in the local copy, there is nothing to read
          AND (l.source_kind <> 'commit' OR EXISTS (
              SELECT 1 FROM commits c WHERE c.repo_id = l.repo_id AND c.sha = l.source_id))
        UNION ALL
        SELECT 'commit', f.commit_sha, 'file', f.path
        FROM files_changed f JOIN repositories r ON r.id = f.repo_id
        WHERE r.name = %(repo)s
    ),
    edges AS MATERIALIZED (
        SELECT from_kind, from_id, to_kind, to_id FROM one_way
        UNION
        SELECT to_kind, to_id, from_kind, from_id FROM one_way
    ),
    walk (kind, id, depth) AS (
        SELECT %(kind)s::text, %(id)s::text, 0
        UNION
        SELECT e.to_kind, e.to_id, w.depth + 1
        FROM walk w JOIN edges e ON e.from_kind = w.kind AND e.from_id = w.id
        -- Without the limit the walk would go back and forth forever
        WHERE w.depth < %(depth)s
          -- One file can connect hundreds of unrelated commits, so the walk does not go through it
          AND (w.kind <> 'file' OR w.depth = 0)
    )
    SELECT kind, id, min(depth) FROM walk
    GROUP BY kind, id HAVING min(depth) > 0
    ORDER BY min(depth), kind, length(id), id
"""


@dataclass
class Node:
    kind: str  # commit, pull_request, issue or file
    id: str  # the full hash, the number or the path
    depth: int  # how many steps away it is, by the shortest way


def find_related(
    conn: psycopg.Connection, repo: str, kind: str, id_: str, depth: int = 1
) -> list[Node]:
    """Return everything that can be reached from the record in this number of steps."""
    if not 1 <= depth <= MAX_DEPTH:
        raise ValueError(f"The depth must be from 1 to {MAX_DEPTH}, not {depth}")
    values = {"repo": repo, "kind": kind, "id": id_, "depth": depth}
    return [Node(*row) for row in conn.execute(FIND_RELATED, values)]
