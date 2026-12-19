# Code Archaeologist

[![CI](https://github.com/OleksandrUzhva/code-archaeologist/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/OleksandrUzhva/code-archaeologist/actions/workflows/ci.yml)

Answers the question "why was this code written this way?"

Point it at a file and a line, and it reconstructs the decision from commits, pull requests, issues and discussions, then explains it with links to the sources.

> **Status: early development.** The project skeleton is in place. The features below are planned, not yet available.

## How it will work

1. **Collect.** Load git history and GitHub data (PRs, issues, comments, reviews) into PostgreSQL.
2. **Index.** Split code and text into chunks, compute embeddings, and build a graph of commit, PR and issue links.
3. **Search.** Combine vector and keyword search, then rerank the results.
4. **Investigate.** An agent calls tools such as `git blame`, index search and link traversal to gather evidence.
5. **Answer.** Write an explanation where every claim points to a commit or PR, or say that the history does not explain it.

## Getting started

Requirements: [uv](https://docs.astral.sh/uv/) and Docker with Compose, on Linux, macOS or WSL2. uv installs a suitable Python if needed.

```bash
git clone https://github.com/OleksandrUzhva/code-archaeologist.git
cd code-archaeologist
cp .env.example .env   # then set your own POSTGRES_PASSWORD
docker compose up -d --build --wait
curl http://127.0.0.1:8000/health
```

For now this starts PostgreSQL and the API. A healthy service answers `{"status":"ok","database":"ok"}`. Interactive API docs are at http://127.0.0.1:8000/docs.

Run the tests:

```bash
uv run --env-file .env pytest
```

Ask a local model a test question (requires [Ollama](https://ollama.com) with the `qwen3:4b` model, not used by the API yet):

```bash
ollama pull qwen3:4b
uv run python -m archaeologist.ask
```

## Roadmap

- [x] Project skeleton
- [x] PostgreSQL, API skeleton, tests and CI
- [ ] Structured commit summaries with an LLM
- [ ] Git and GitHub data sync
- [ ] Semantic search over commits and PRs
- [ ] Answers with citations: code chunking, hybrid search, reranking
- [ ] Quality evaluation: retrieval and answer metrics
- [ ] Investigation agent with tools
- [ ] Link graph between commits, PRs and issues
- [ ] Multi-agent orchestration
- [ ] Tracing, cost control, prompt injection protection
- [ ] MCP server and web interface

## Design decisions

The reasoning behind the main choices is in [DECISIONS.md](DECISIONS.md) (in Russian).
