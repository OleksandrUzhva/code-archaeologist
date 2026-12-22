"""Find commits and pull requests that are close to a question in meaning."""

from dataclasses import dataclass
from datetime import datetime

import psycopg

from archaeologist import db
from archaeologist.embed import MODEL, embed_question

LIMIT = 10

# <=> is a distance: the smaller it is, the closer the meaning.
# Embeddings of another model are skipped, their numbers mean something else.
FIND_CLOSEST = """
    SELECT 'commit', r.name, c.sha, c.authored_at, c.message,
           c.embedding <=> %(question)s::vector AS distance
    FROM commits c JOIN repositories r ON r.id = c.repo_id
    WHERE c.embedding_model = %(model)s
    UNION ALL
    SELECT 'pull request', r.name, p.number::text, p.created_at, p.title,
           p.embedding <=> %(question)s::vector AS distance
    FROM pull_requests p JOIN repositories r ON r.id = p.repo_id
    WHERE p.embedding_model = %(model)s
    ORDER BY distance
    LIMIT %(limit)s
"""


@dataclass
class Result:
    kind: str
    repository: str
    id: str
    date: datetime
    text: str
    distance: float

    @property
    def title(self) -> str:
        """The first line of the commit message or the title of the pull request."""
        return self.text.strip().splitlines()[0]

    @property
    def url(self) -> str:
        page = "commit" if self.kind == "commit" else "pull"
        return f"https://github.com/{self.repository}/{page}/{self.id}"


def search(question: str) -> list[Result]:
    """Return the closest commits and pull requests, the best one first."""
    embedding = str(embed_question(question))
    with db.connect() as conn:
        return find_closest(conn, embedding)


def find_closest(conn: psycopg.Connection, embedding: str) -> list[Result]:
    rows = conn.execute(FIND_CLOSEST, {"question": embedding, "model": MODEL, "limit": LIMIT})
    return [Result(*row) for row in rows]
