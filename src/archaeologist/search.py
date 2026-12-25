"""Find commits, pull requests and code by the meaning of a question or by its words."""

from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, time, timedelta

from archaeologist import db, rerank
from archaeologist.embed import CODE_TASK, MODEL, QUESTION_TASK, embed_question

LIMIT = 10

# meaning compares embeddings, words looks for the words of the question, both joins the two lists,
# best lets the reranker sort the joined list.
WAYS = ("best", "both", "meaning", "words")

# How many records of each list are joined, and how many the reranker sorts.
# A record can be low in both lists and still win.
CANDIDATES = 50

# The number from the paper about Reciprocal Rank Fusion. It makes close places almost equal,
# so a record found in both lists beats the first record of only one of them.
RRF_SMOOTHING = 60

# A merge commit repeats its pull request, which is searched anyway, and takes the place
# of a more useful record. These are the messages that git and GitHub write by themselves.
MERGE_MESSAGE = "^Merge (pull request|branch|branches|remote-tracking branch|tag|commit) "

IN_REPOSITORY = "(%(repo)s::text IS NULL OR r.name = %(repo)s)"

# The filters work before the sorting, so all the results come from the matching records.
# A filter that is not set is NULL and lets everything through.
# {score} and {match} depend on the way of searching, see BY_MEANING and BY_WORDS.
FIND_HISTORY = """
    SELECT 'commit', r.name, c.sha, c.authored_at, c.message,
           {score} AS score
    FROM commits c JOIN repositories r ON r.id = c.repo_id
    WHERE {match}
      AND (%(repo)s::text IS NULL OR r.name = %(repo)s)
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
           {score} AS score
    FROM pull_requests p JOIN repositories r ON r.id = p.repo_id
    WHERE {match}
      AND (%(repo)s::text IS NULL OR r.name = %(repo)s)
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
    ORDER BY score {order}
    LIMIT %(limit)s
"""


FIND_CODE = """
    SELECT r.name, c.path, c.signature, c.start_line, c.end_line, c.content,
           {score} AS score
    FROM code_chunks c JOIN repositories r ON r.id = c.repo_id
    WHERE {match}
      AND (%(repo)s::text IS NULL OR r.name = %(repo)s)
    ORDER BY score {order}
    LIMIT %(limit)s
"""

# <=> is a distance: the smaller it is, the closer the meaning.
# Embeddings of another model are skipped, their numbers mean something else.
BY_MEANING = {
    "score": "embedding <=> %(question)s::vector",
    "match": "embedding_model = %(model)s",
    "order": "ASC",
}

# Every word of the question adds its relevance multiplied by its weight.
# 1 makes long texts less important: they contain many words by chance.
BY_WORDS = {
    "score": """(
        SELECT sum(weight * ts_rank(words, word::tsquery, 1))
        FROM unnest(%(words)s::text[], %(weights)s::float8[]) AS question (word, weight)
    )""",
    # One common word is enough to be found, more words give a better place.
    "match": "words @@ array_to_string(%(words)s::text[], ' | ')::tsquery",
    "order": "DESC",
}

# A rare word, such as a name of a function, says more than a word from every second text.
# This is how the BM25 formula measures the rarity.
WEIGH_WORDS = """
    SELECT word, ln(1 + (total - found + 0.5) / (found + 0.5))
    FROM (
        SELECT quote_literal(word) AS word,
               (SELECT count(*) FROM ({texts}) AS t) AS total,
               (SELECT count(*) FROM ({texts}) AS t
                WHERE t.words @@ quote_literal(word)::tsquery) AS found
        FROM unnest(tsvector_to_array(search_words(%(question)s))) AS word
    ) AS counts
"""
# The rarity is counted inside the chosen repository: a word that is common in one project can be
# rare in another one.
TEXTS = f"""
    SELECT t.words FROM {{table}} t JOIN repositories r ON r.id = t.repo_id
    WHERE {IN_REPOSITORY}
"""
HISTORY_TEXTS = " UNION ALL ".join(TEXTS.format(table=t) for t in ("commits", "pull_requests"))
CODE_TEXTS = TEXTS.format(table="code_chunks")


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
    # A distance for the search by meaning: smaller is better.
    # A relevance for the other ways and for the reranker: bigger is better.
    score: float

    @property
    def title(self) -> str:
        """The first line of the commit message or the title of the pull request."""
        return self.text.strip().splitlines()[0]

    @property
    def url(self) -> str:
        page = "commit" if self.kind == "commit" else "pull"
        return f"https://github.com/{self.repository}/{page}/{self.id}"


@dataclass
class CodeResult:
    repository: str
    path: str
    signature: str | None
    start_line: int
    end_line: int
    content: str
    # A distance for the search by meaning: smaller is better.
    # A relevance for the other ways and for the reranker: bigger is better.
    score: float

    @property
    def url(self) -> str:
        lines = f"L{self.start_line}-L{self.end_line}"
        return f"https://github.com/{self.repository}/blob/HEAD/{self.path}#{lines}"


def search(
    question: str,
    filters: Filters | None = None,
    way: str = "best",
    limit: int = LIMIT,
    queries: Iterable[str] = (),
    repo: str | None = None,
) -> list[Result]:
    """Return the best commits and pull requests for the question, the best one first.

    repo is the full name of a repository, without it all the saved ones are searched.

    The queries say the same in other words. They only add candidates to the ways best and both,
    the reranker always compares the records with the question itself.
    """
    if way == "best":
        found = search(question, filters, "both", CANDIDATES, queries, repo)
        return sort_by_answer(question, found, [result.text for result in found])[:limit]
    if way == "both":
        lists = [
            search(text, filters, one, CANDIDATES, repo=repo)
            for text in [question, *queries]
            for one in ("meaning", "words")
        ]
        return join_lists(lists, lambda result: (result.repository, result.kind, result.id))[:limit]

    filters = filters or Filters()
    # The last day is included, so the end is the beginning of the next day.
    end = filters.until + timedelta(days=1) if filters.until else None
    values = {
        "merge": MERGE_MESSAGE,
        "author": filters.author,
        "start": start_of_day(filters.since),
        "end": start_of_day(end),
        "file": filters.file,
        "limit": limit,
        "repo": repo,
    }
    if way == "words":
        rows = find_by_words(FIND_HISTORY, question, HISTORY_TEXTS, values)
    else:
        rows = find_by_meaning(FIND_HISTORY, question, QUESTION_TASK, values)
    return [Result(*row) for row in rows]


def sort_by_answer[Found: (Result, CodeResult)](
    question: str, found: list[Found], texts: list[str]
) -> list[Found]:
    """Sort the records by how well their texts answer the question."""
    scores = rerank.score(question, texts)
    scored = [replace(record, score=score) for record, score in zip(found, scores, strict=True)]
    return sorted(scored, key=lambda record: record.score, reverse=True)


def join_lists[Found: (Result, CodeResult)](
    lists: list[list[Found]], get_key: Callable[[Found], tuple]
) -> list[Found]:
    """Join several lists by places: scores of different searches cannot be compared.

    Every list gives a record 1 / (60 + place) points, the points are added up.
    """
    points = defaultdict(float)
    records = {}
    for results in lists:
        for place, result in enumerate(results, start=1):
            key = get_key(result)
            points[key] += 1 / (RRF_SMOOTHING + place)
            records[key] = result
    best = sorted(points, key=points.get, reverse=True)
    return [replace(records[key], score=points[key]) for key in best]


def start_of_day(day: date | None) -> datetime | None:
    return datetime.combine(day, time.min, UTC) if day else None


def search_code(
    question: str,
    way: str = "best",
    limit: int = LIMIT,
    queries: Iterable[str] = (),
    repo: str | None = None,
) -> list[CodeResult]:
    """Return the best pieces of the current code, the queries and repo work as in search."""
    if way == "best":
        found = search_code(question, "both", CANDIDATES, queries, repo)
        texts = [f"{code.path}\n{code.signature or ''}\n{code.content}" for code in found]
        return sort_by_answer(question, found, texts)[:limit]
    if way == "both":
        lists = [
            search_code(text, one, CANDIDATES, repo=repo)
            for text in [question, *queries]
            for one in ("meaning", "words")
        ]
        joined = join_lists(lists, lambda code: (code.repository, code.path, code.start_line))
        return joined[:limit]

    values = {"limit": limit, "repo": repo}
    if way == "words":
        rows = find_by_words(FIND_CODE, question, CODE_TEXTS, values)
    else:
        rows = find_by_meaning(FIND_CODE, question, CODE_TASK, values)
    return [CodeResult(*row) for row in rows]


def find_by_meaning(query: str, question: str, task: str, values: dict) -> list[tuple]:
    # The model can take a while, so ask it before connecting to the database.
    embedding = str(embed_question(question, task))
    values = values | {"question": embedding, "model": MODEL}
    with db.connect() as conn:
        return conn.execute(query.format(**BY_MEANING), values).fetchall()


def find_by_words(query: str, question: str, texts: str, values: dict) -> list[tuple]:
    with db.connect() as conn:
        weigh = WEIGH_WORDS.format(texts=texts)
        weights = dict(conn.execute(weigh, values | {"question": question}).fetchall())
        values = values | {"words": list(weights), "weights": list(weights.values())}
        return conn.execute(query.format(**BY_WORDS), values).fetchall()
