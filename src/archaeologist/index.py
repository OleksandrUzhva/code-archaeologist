"""Calculate embeddings of commits, pull requests and code and save them to the database."""

import hashlib

import psycopg

from archaeologist import db
from archaeologist.embed import MODEL, embed

BATCH_SIZE = 32

# Ollama gives the model 4096 tokens by default and silently cuts off the rest.
# 8000 characters of the longest pull requests take up to about 2800 tokens.
MAX_CHARS = 8000

READ_COMMITS = """
    SELECT repo_id, sha, message, embedding_hash, embedding_model
    FROM commits ORDER BY repo_id, sha
"""
SAVE_COMMIT = """
    UPDATE commits SET embedding = %s::vector, embedding_hash = %s, embedding_model = %s
    WHERE repo_id = %s AND sha = %s
"""
READ_PULL_REQUESTS = """
    SELECT repo_id, number, concat_ws(E'\\n\\n', title, body), embedding_hash, embedding_model
    FROM pull_requests ORDER BY repo_id, number
"""
SAVE_PULL_REQUEST = """
    UPDATE pull_requests SET embedding = %s::vector, embedding_hash = %s, embedding_model = %s
    WHERE repo_id = %s AND number = %s
"""


READ_CODE = """
    SELECT repo_id, id, concat_ws(E'\\n', path, signature, content), embedding_hash, embedding_model
    FROM code_chunks ORDER BY repo_id, path, start_line
"""
SAVE_CODE = """
    UPDATE code_chunks SET embedding = %s::vector, embedding_hash = %s, embedding_model = %s
    WHERE repo_id = %s AND id = %s
"""


def index() -> None:
    """Update the embeddings of all repositories and print the result."""
    with db.connect() as conn:
        # Every batch is saved at once, so an interrupted run continues where it stopped.
        conn.autocommit = True
        for name, read, save in [
            ("Commits", READ_COMMITS, SAVE_COMMIT),
            ("Pull requests", READ_PULL_REQUESTS, SAVE_PULL_REQUEST),
            ("Code", READ_CODE, SAVE_CODE),
        ]:
            updated, unchanged = index_table(conn, read, save)
            print(f"{name}: {updated} embeddings calculated, {unchanged} up to date")


def index_table(conn: psycopg.Connection, read: str, save: str) -> tuple[int, int]:
    """Update the outdated embeddings of one table, return how many were updated and kept."""
    outdated = []
    unchanged = 0
    for repo_id, key, full_text, saved_hash, saved_model in conn.execute(read):
        text = full_text[:MAX_CHARS]
        if not text.strip():
            continue  # there is no meaning to search for
        text_hash = get_hash(text)
        if saved_hash == text_hash and saved_model == MODEL:
            unchanged += 1
        else:
            outdated.append((repo_id, key, text, text_hash))

    for start in range(0, len(outdated), BATCH_SIZE):
        batch = outdated[start : start + BATCH_SIZE]
        save_batch(conn, save, batch)
        print(f"  {start + len(batch)} of {len(outdated)}", flush=True)
    return len(outdated), unchanged


def get_hash(text: str) -> str:
    """Return a short fingerprint: the same text always gives the same one."""
    return hashlib.sha256(text.encode()).hexdigest()


def save_batch(conn: psycopg.Connection, save: str, batch: list[tuple]) -> None:
    embeddings = embed([text for _, _, text, _ in batch])
    rows = [
        (str(embedding), text_hash, MODEL, repo_id, key)
        # strict stops the program if the model returned fewer embeddings than texts.
        for (repo_id, key, _, text_hash), embedding in zip(batch, embeddings, strict=True)
    ]
    with conn.transaction(), conn.cursor() as cursor:
        cursor.executemany(save, rows)
