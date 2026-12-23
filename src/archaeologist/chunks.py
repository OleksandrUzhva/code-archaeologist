"""Split the code of a repository into pieces and save them to the database."""

from dataclasses import dataclass

import psycopg

CHUNK_LINES = 50


@dataclass
class Chunk:
    path: str
    start_line: int
    end_line: int
    content: str


def split_file(path: str, text: str) -> list[Chunk]:
    """Cut the file every 50 lines, no matter what is written there."""
    # splitlines() also splits on rare characters that git and GitHub do not count as new lines.
    lines = text.removesuffix("\n").split("\n")
    chunks = []
    for start in range(0, len(lines), CHUNK_LINES):
        piece = lines[start : start + CHUNK_LINES]
        content = "\n".join(piece)
        if content.strip():
            chunks.append(Chunk(path, start + 1, start + len(piece), content))
    return chunks


def save_chunks(conn: psycopg.Connection, repo_id: int, chunks: list[Chunk]) -> None:
    """Make the saved pieces the same as the given ones. Unchanged pieces keep their embeddings."""
    with conn.transaction(), conn.cursor() as cursor:
        cursor.execute(
            """
            DELETE FROM code_chunks c
            WHERE repo_id = %s AND NOT EXISTS (
                SELECT FROM unnest(%s::text[], %s::integer[]) AS new (path, start_line)
                WHERE new.path = c.path AND new.start_line = c.start_line
            )
            """,
            [repo_id, [chunk.path for chunk in chunks], [chunk.start_line for chunk in chunks]],
        )
        # The old embedding describes the old code, so it is removed together with it.
        cursor.executemany(
            """
            INSERT INTO code_chunks AS c (repo_id, path, start_line, end_line, content)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (repo_id, path, start_line) DO UPDATE SET
                end_line = EXCLUDED.end_line, content = EXCLUDED.content,
                embedding = NULL, embedding_hash = NULL, embedding_model = NULL
            WHERE c.content <> EXCLUDED.content
            """,
            [(repo_id, c.path, c.start_line, c.end_line, c.content) for c in chunks],
        )
