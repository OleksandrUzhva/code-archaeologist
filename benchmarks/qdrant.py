"""Compare PostgreSQL with Qdrant on the same embeddings. The database is only read."""

import json
import time

import httpx2
from common import LIMIT, Distances, embed_questions, measure, report

from archaeologist import db

URL = "http://localhost:6333"
COLLECTION = "/collections/history"
BATCH_SIZE = 256

# Qdrant has no joins, so the files are collected here and copied into every point.
READ = """
    SELECT 'commit', c.sha, c.author, extract(year FROM c.authored_at)::int, c.embedding::text,
           ARRAY(SELECT path FROM files_changed f
                 WHERE f.repo_id = c.repo_id AND f.commit_sha = c.sha)
    FROM commits c WHERE c.embedding IS NOT NULL
      AND c.repo_id = (SELECT id FROM repositories WHERE name = 'pallets/flask')
    UNION ALL
    SELECT 'pull request', p.number::text, p.author, extract(year FROM p.created_at)::int,
           p.embedding::text,
           ARRAY(SELECT DISTINCT f.path FROM links l
                 JOIN files_changed f ON f.repo_id = l.repo_id AND f.commit_sha = l.source_id
                 WHERE l.repo_id = p.repo_id AND l.target_number = p.number
                   AND l.source_kind = 'commit' AND l.kind = 'part_of')
    FROM pull_requests p WHERE p.embedding IS NOT NULL
      AND p.repo_id = (SELECT id FROM repositories WHERE name = 'pallets/flask')
"""
SEARCH = """
    SELECT embedding <=> %(question)s::vector AS distance FROM commits
    WHERE (%(year)s::int IS NULL OR extract(year FROM authored_at) = %(year)s)
      AND repo_id = (SELECT id FROM repositories WHERE name = 'pallets/flask')
    UNION ALL
    SELECT embedding <=> %(question)s::vector FROM pull_requests
    WHERE (%(year)s::int IS NULL OR extract(year FROM created_at) = %(year)s)
      AND repo_id = (SELECT id FROM repositories WHERE name = 'pallets/flask')
    ORDER BY distance LIMIT %(limit)s
"""


def main() -> None:
    vectors = embed_questions()
    with db.connect() as conn, httpx2.Client(base_url=URL, timeout=60) as client:

        def postgres(year: int | None = None):
            def ask(vector: list[float]) -> Distances:
                values = {"question": str(vector), "year": year, "limit": LIMIT}
                return [distance for (distance,) in conn.execute(SEARCH, values)]

            return ask

        def qdrant(year: int | None = None, **params):
            conditions = [{"key": "year", "match": {"value": year}}] if year else []

            def ask(vector: list[float]) -> Distances:
                body = {
                    "query": vector,
                    "limit": LIMIT,
                    "with_payload": True,
                    "filter": {"must": conditions},
                    "params": params,
                }
                points = call(client, "POST", "/points/query", body)["points"]
                # The score is a similarity: the larger, the closer. A distance is the opposite.
                return [1 - point["score"] for point in points]

            return ask

        rows = conn.execute(READ).fetchall()
        load(client, rows)

        exact = measure(postgres(), vectors)
        exact_2021 = measure(postgres(2021), vectors)
        report("PostgreSQL, exact", exact[0], exact)
        report("Qdrant, exact", exact[0], measure(qdrant(exact=True), vectors))
        report("filter by year, PostgreSQL, exact", exact_2021[0], exact_2021)
        report("filter by year, Qdrant, no index", exact_2021[0], measure(qdrant(2021), vectors))

        build_index(client, len(rows))
        for ef in (40, 128, 200):
            report(f"Qdrant, HNSW, hnsw_ef = {ef}", exact[0], measure(qdrant(hnsw_ef=ef), vectors))
        report("filter by year, Qdrant, HNSW", exact_2021[0], measure(qdrant(2021), vectors))

        for path in ("src/flask/app.py", "app.py"):
            condition = {"must": [{"key": "files", "match": {"value": path}}]}
            found = call(client, "POST", "/points/count", {"filter": condition})
            print(f"records found by the file {path}: {found['count']}")


def call(client: httpx2.Client, method: str, path: str, body: dict | None = None):
    response = client.request(method, COLLECTION + path, json=body)
    response.raise_for_status()
    return response.json()["result"]


def load(client: httpx2.Client, rows: list[tuple]) -> None:
    start = time.perf_counter()
    call(client, "PUT", "", {"vectors": {"size": 1024, "distance": "Cosine"}})
    # Qdrant recommends an index for every field that is used in filters.
    call(client, "PUT", "/index?wait=true", {"field_name": "year", "field_schema": "integer"})
    points = [
        {
            "id": number,
            "vector": json.loads(embedding),
            "payload": {"kind": kind, "key": key, "author": author, "year": year, "files": files},
        }
        for number, (kind, key, author, year, embedding, files) in enumerate(rows)
    ]
    for first in range(0, len(points), BATCH_SIZE):
        batch = points[first : first + BATCH_SIZE]
        call(client, "PUT", "/points?wait=true", {"points": batch})
    seconds = time.perf_counter() - start
    indexed = call(client, "GET", "")["indexed_vectors_count"]
    print(f"\n{len(points)} records loaded in {seconds:.0f} s, {indexed} of them in the index")


def build_index(client: httpx2.Client, count: int) -> None:
    """Make Qdrant build the index: by default it does not do it for so little data."""
    start = time.perf_counter()
    call(client, "PATCH", "", {"optimizers_config": {"indexing_threshold": 100}})
    while True:
        info = call(client, "GET", "")
        seconds = time.perf_counter() - start
        if info["status"] == "green" and info["indexed_vectors_count"] >= count:
            print(f"index: built in {seconds:.0f} s")
            return
        if seconds > 60:
            raise RuntimeError(f"The index is not ready: {info['indexed_vectors_count']} records")
        time.sleep(0.5)


if __name__ == "__main__":
    main()
