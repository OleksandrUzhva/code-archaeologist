"""Find commits, pull requests and code that are close to a question in meaning."""

from dataclasses import dataclass
from datetime import UTC, date, datetime, time, timedelta

import psycopg

from archaeologist import db
from archaeologist.embed import CODE_TASK, MODEL, embed_question

LIMIT = 10

# A merge commit repeats its pull request, which is searched anyway, and takes the place
# of a more useful record. These are the messages that git and GitHub write by themselves.
MERGE_MESSAGE = "^Merge (pull request|branch|branches|remote-tracking branch|tag|commit) "

# The filters work before the sorting, so all the results come from the matching records.
# A filter that is not set is NULL and lets everything through.
#
# <=> is a distance: the smaller it is, the closer the meaning.
# Embeddings of another model are skipped, their numbers mean something else.
FIND_CLOSEST = """
    SELECT 'commit', r.name, c.sha, c.authored_at, c.message,
           c.embedding <=> %(question)s::vector AS distance
    FROM commits c JOIN repositories r ON r.id = c.repo_id
    WHERE c.embedding_model = %(model)s
      AND NOT c.message ~ %(merge)s
      AND (%(author)s::text IS NULL OR strpos(lower(c.author), lower(%(author)s)) > 0)
      AND (%(start)s::timestamptz IS NULL OR c.authored_at >= %(start)s)
      AND (%(end)s::timestamptz IS NULL OR c.authored_at < %(end)s)
      AND (%(file)s::text IS NULL OR EXISTS (
          SELECT FROM files_changed f
          WHERE f.repo_id = c.repo_id AND f.commit_sha = c.sha
            AND (f.path = %(file)s OR starts_with(reverse(f.path), reverse('/' || %(file)s)))
      ))
    UNION ALL
    SELECT 'pull request', r.name, p.number::text, p.created_at,
           concat_ws(E'\\n\\n', p.title, p.body),
           p.embedding <=> %(question)s::vector AS distance
    FROM pull_requests p JOIN repositories r ON r.id = p.repo_id
    WHERE p.embedding_model = %(model)s
      AND (%(author)s::text IS NULL OR strpos(lower(p.author), lower(%(author)s)) > 0)
      AND (%(start)s::timestamptz IS NULL OR p.created_at >= %(start)s)
      AND (%(end)s::timestamptz IS NULL OR p.created_at < %(end)s)
      -- The files of a pull request are the files of its commits.
      AND (%(file)s::text IS NULL OR EXISTS (
          SELECT FROM links l
          JOIN files_changed f ON f.repo_id = l.repo_id AND f.commit_sha = l.source_id
          WHERE l.repo_id = p.repo_id AND l.target_number = p.number
            AND l.source_kind = 'commit' AND l.kind = 'part_of'
            AND (f.path = %(file)s OR starts_with(reverse(f.path), reverse('/' || %(file)s)))
      ))
    ORDER BY distance
    LIMIT %(limit)s
"""


@dataclass
class Filters:
    """Exact conditions for the search. None means that the condition is not set."""

    author: str | None = None
    since: date | None = None
    until: date | None = None
    file: str | None = None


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


def search(question: str, filters: Filters | None = None) -> list[Result]:
    """Return the closest commits and pull requests, the best one first."""
    embedding = str(embed_question(question))
    with db.connect() as conn:
        return find_closest(conn, embedding, filters or Filters())


def find_closest(conn: psycopg.Connection, embedding: str, filters: Filters) -> list[Result]:
    # The last day is included, so the end is the beginning of the next day.
    end = filters.until + timedelta(days=1) if filters.until else None
    values = {
        "question": embedding,
        "model": MODEL,
        "limit": LIMIT,
        "merge": MERGE_MESSAGE,
        "author": filters.author,
        "start": start_of_day(filters.since),
        "end": start_of_day(end),
        "file": filters.file,
    }
    return [Result(*row) for row in conn.execute(FIND_CLOSEST, values)]


def start_of_day(day: date | None) -> datetime | None:
    return datetime.combine(day, time.min, UTC) if day else None


FIND_CLOSEST_CODE = """
    SELECT r.name, c.path, c.signature, c.start_line, c.end_line, c.content,
           c.embedding <=> %(question)s::vector AS distance
    FROM code_chunks c JOIN repositories r ON r.id = c.repo_id
    WHERE c.embedding_model = %(model)s
    ORDER BY distance
    LIMIT %(limit)s
"""


@dataclass
class CodeResult:
    repository: str
    path: str
    signature: str | None
    start_line: int
    end_line: int
    content: str
    distance: float

    @property
    def url(self) -> str:
        lines = f"L{self.start_line}-L{self.end_line}"
        return f"https://github.com/{self.repository}/blob/HEAD/{self.path}#{lines}"


def search_code(question: str) -> list[CodeResult]:
    """Return the closest pieces of the current code, the best one first."""
    values = {
        "question": str(embed_question(question, CODE_TASK)),
        "model": MODEL,
        "limit": LIMIT,
    }
    with db.connect() as conn:
        return [CodeResult(*row) for row in conn.execute(FIND_CLOSEST_CODE, values)]
