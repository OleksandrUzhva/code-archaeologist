"""Compare exact search in PostgreSQL with the HNSW index of pgvector.

Works in a temporary database and deletes it at the end. The real database is only read.
"""

import os
import time
from uuid import uuid4

import psycopg
from common import LIMIT, Distances, embed_questions, measure, report
from psycopg import sql

from archaeologist import db

SIZE = 40_000  # the larger data set, the smaller one is everything in the database

READ = """
    SELECT extract(year FROM authored_at)::int, embedding::text
    FROM commits WHERE embedding IS NOT NULL
      AND repo_id = (SELECT id FROM repositories WHERE name = 'pallets/flask')
    UNION ALL
    SELECT extract(year FROM created_at)::int, embedding::text
    FROM pull_requests WHERE embedding IS NOT NULL
      AND repo_id = (SELECT id FROM repositories WHERE name = 'pallets/flask')
"""
# There is not enough real data, so the sum of two random real embeddings makes a new one.
ADD_SYNTHETIC = """
    INSERT INTO items (year, embedding)
    SELECT a.year, l2_normalize(a.embedding + b.embedding)
    FROM (SELECT ceil(random() * %(real)s)::int AS x, ceil(random() * %(real)s)::int AS y
          FROM generate_series(1, %(missing)s)) pairs
    JOIN items a ON a.id = pairs.x JOIN items b ON b.id = pairs.y
"""


def main() -> None:
    vectors = embed_questions()
    name = f"bench_{uuid4().hex}"
    with db.connect() as real:
        real.autocommit = True
        rows = real.execute(READ).fetchall()
        real.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
        try:
            os.environ["POSTGRES_DB"] = name
            with db.connect() as conn:
                conn.autocommit = True
                create_items(conn, rows)
                compare(conn, vectors)
                conn.execute(ADD_SYNTHETIC, {"real": len(rows), "missing": SIZE - len(rows)})
                compare(conn, vectors)
        finally:
            real.execute(sql.SQL("DROP DATABASE {} WITH (FORCE)").format(sql.Identifier(name)))


def create_items(conn: psycopg.Connection, rows: list[tuple]) -> None:
    conn.execute("CREATE EXTENSION vector")
    conn.execute(
        "CREATE TABLE items (id int GENERATED ALWAYS AS IDENTITY PRIMARY KEY,"
        " year int, embedding vector(1024))"
    )
    with conn.cursor().copy("COPY items (year, embedding) FROM STDIN") as copy:
        for row in rows:
            copy.write_row(row)


def compare(conn: psycopg.Connection, vectors: list[list[float]]) -> None:
    def search(where: str = ""):
        query = f"SELECT embedding <=> %s::vector AS d FROM items {where} ORDER BY d LIMIT {LIMIT}"

        def ask(vector: list[float]) -> Distances:
            return [distance for (distance,) in conn.execute(query, [str(vector)])]

        return ask

    conn.execute("ANALYZE items")
    row = conn.execute("SELECT count(*) FROM items").fetchone()
    print(f"\n{row[0]} records")
    exact = measure(search(), vectors)
    report("exact", exact[0], exact)
    exact_2021 = measure(search("WHERE year = 2021"), vectors)

    build_index(conn)
    conn.execute("SET enable_seqscan = off")  # otherwise the planner may choose the exact search
    for ef in (40, 100, 200):
        conn.execute(f"SET hnsw.ef_search = {ef}")
        report(f"HNSW, ef_search = {ef}", exact[0], measure(search(), vectors))

    conn.execute("SET hnsw.ef_search = 40")
    report("filter by year, exact", exact_2021[0], exact_2021)
    for mode in ("off", "strict_order"):
        conn.execute(f"SET hnsw.iterative_scan = {mode}")
        found = measure(search("WHERE year = 2021"), vectors)
        report(f"filter by year, HNSW, iterative_scan = {mode}", exact_2021[0], found)
    conn.execute("RESET ALL")
    conn.execute("DROP INDEX items_hnsw")


def build_index(conn: psycopg.Connection) -> None:
    # A parallel build needs more shared memory than a container has by default.
    conn.execute("SET max_parallel_maintenance_workers = 0")
    conn.execute("SET maintenance_work_mem = '1GB'")
    start = time.perf_counter()
    conn.execute("CREATE INDEX items_hnsw ON items USING hnsw (embedding vector_cosine_ops)")
    seconds = time.perf_counter() - start
    row = conn.execute("SELECT pg_relation_size('items_hnsw') / 1024 / 1024").fetchone()
    print(f"index: built in {seconds:.0f} s, {row[0]} MB")


if __name__ == "__main__":
    main()
