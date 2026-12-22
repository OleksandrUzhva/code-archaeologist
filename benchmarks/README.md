# Vector search benchmarks

Two questions about the search over commits and pull requests:

1. Does it need an HNSW index?
2. Should the embeddings move from PostgreSQL to a separate vector database, Qdrant?

**Short answer: not yet.** With 8471 records the exact search in PostgreSQL takes about 26 ms and never misses a record.

## Setup

- Data: the embeddings of 5566 commits and 2905 pull requests of [Flask](https://github.com/pallets/flask), 1024 numbers each.
- 20 questions in Russian and English, the 10 closest records for each. The time is the median of one run, measured by the client. The questions are turned into embeddings beforehand, so this time is not included.
- **Recall** is the share of the results of the exact search that were found.
- PostgreSQL 18 with pgvector 1.0.0 and Qdrant 1.21.0 in Docker on WSL2, on one laptop. Results on other computers will differ.

## HNSW index in PostgreSQL

| Records | Search | Time | Recall |
|---|---|---|---|
| 8471 | exact | 25.9 ms | 1.000 |
| 8471 | HNSW, `ef_search` 40 (default) | 1.4 ms | 0.980 |
| 8471 | HNSW, `ef_search` 200 | 2.6 ms | 1.000 |
| 40000 | exact | 186.6 ms | 1.000 |
| 40000 | HNSW, `ef_search` 40 (default) | 4.3 ms | 0.930 |
| 40000 | HNSW, `ef_search` 200 | 9.0 ms | 0.985 |

The index takes 3 seconds and 61 MB for 8471 records, 28 seconds and 307 MB for 40000. The larger set is synthetic: it is filled up with sums of random pairs of real embeddings.

**Filters need care.** The index first finds the closest records and only then applies `WHERE`. With a filter by year it returned 3.6 results instead of 10 on average. With `hnsw.iterative_scan = strict_order` it returned all 10 with a recall of 0.945. The exact search with the same filter takes 3.7 ms.

## PostgreSQL and Qdrant

8471 records:

| Search | Time | Recall |
|---|---|---|
| PostgreSQL, exact | 27.8 ms | 1.000 |
| Qdrant, exact | 3.5 ms | 1.000 |
| Qdrant, HNSW, `hnsw_ef` 128 | 3.5 ms | 0.995 |
| Filter by year: PostgreSQL, exact | 5.5 ms | 1.000 |
| Filter by year: Qdrant, HNSW | 2.7 ms | 1.000 |

- Qdrant is faster even without an index. By default it does not build one for so little data, the benchmark makes it do so.
- Its filters return all 10 results without extra settings.
- It has no joins: the changed files are collected in PostgreSQL and copied into every point. The filter matches a whole path, so `app.py` does not find `src/flask/app.py`.
- It would be a second service with a second copy of the data that has to be kept in sync.

The two tables cannot be compared with each other: the first one uses a simpler query over a single table.

## Run

The database must be filled with `archaeologist sync` and `archaeologist index`, and Ollama must be running. The benchmarks only read it: the first one works in a temporary database, the second one in a temporary container.

```bash
uv run --env-file .env python benchmarks/hnsw.py

docker run -d --rm --name qdrant-bench -p 127.0.0.1:6333:6333 qdrant/qdrant:v1.21.0
uv run --env-file .env python benchmarks/qdrant.py
docker rm -f -v qdrant-bench
```
