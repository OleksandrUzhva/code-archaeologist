"""Split the code of a repository into functions and classes and save them to the database."""

from collections import defaultdict
from dataclasses import dataclass

import psycopg
import tree_sitter_python
from tree_sitter import Language, Node, Parser

PYTHON = Language(tree_sitter_python.language())

# A longer piece is cut into parts with the same signature.
MAX_LINES = 150


@dataclass
class Chunk:
    path: str
    # The function or the class with its parameters, None for the code outside of them.
    signature: str | None
    start_line: int
    end_line: int
    content: str


def split_file(path: str, text: str) -> list[Chunk]:
    """Make one piece of every function and method, and pieces of the code between them."""
    # splitlines() also splits on rare characters that git and GitHub do not count as new lines.
    lines = text.split("\n")
    root = Parser(PYTHON).parse(text.encode()).root_node
    chunks = []
    for signature, start, end in split_block(root, "", None, 0, len(lines) - 1):
        # Empty lines at the edges belong to nobody.
        while start <= end and not lines[start].strip():
            start += 1
        while start <= end and not lines[end].strip():
            end -= 1
        for first in range(start, end + 1, MAX_LINES):
            last = min(first + MAX_LINES - 1, end)
            content = "\n".join(lines[first : last + 1])
            # The parser counts lines from 0, people count them from 1.
            chunks.append(Chunk(path, signature, first + 1, last + 1, content))
    return chunks


def split_block(
    block: Node, prefix: str, signature: str | None, start: int, end: int
) -> list[tuple[str | None, int, int]]:
    """Return the signature, the first and the last line of every piece of a file or a class."""
    pieces = []
    position = start  # everything before this line already belongs to some piece
    comment_start = None
    for node in block.children:
        if node.type == "comment":
            if comment_start is None:
                comment_start = node.start_point.row
            continue
        definition = node.child_by_field_name("definition") or node  # skip the decorators
        if definition.type in ("function_definition", "class_definition"):
            # Comments right above a function describe it.
            first = node.start_point.row if comment_start is None else comment_start
            first = max(first, position)
            last = node.end_point.row
            pieces.append((signature, position, first - 1))
            name = prefix + get_text(definition, "name")
            inner_signature = name + get_signature(definition)
            if definition.type == "class_definition":
                body = definition.child_by_field_name("body")
                pieces += split_block(body, f"{name}.", inner_signature, first, last)
            else:
                pieces.append((inner_signature, first, last))
            position = last + 1
        comment_start = None
    pieces.append((signature, position, end))
    return pieces


def get_signature(definition: Node) -> str:
    """Return the parameters and the type of the result, or the parents of a class."""
    result = get_text(definition, "return_type")
    return (
        get_text(definition, "parameters")
        + get_text(definition, "superclasses")
        + (f" -> {result}" if result else "")
    )


def get_text(node: Node, field: str) -> str:
    """Return the text of one part of the node in one line."""
    part = node.child_by_field_name(field)
    if part is None:
        return ""
    text = " ".join(part.text.decode().split())
    # What is left of parameters that took several lines.
    return text.replace("( ", "(").replace(", )", ")").replace(" )", ")")


def save_chunks(conn: psycopg.Connection, repo_id: int, chunks: list[Chunk]) -> None:
    """Make the saved pieces the same as the given ones.

    A piece with the same text keeps its embedding, even if it moved to other lines.
    """
    with conn.transaction(), conn.cursor() as cursor:
        saved = defaultdict(list)
        for id_, path, signature, content in cursor.execute(
            "SELECT id, path, signature, content FROM code_chunks"
            " WHERE repo_id = %s ORDER BY start_line",
            [repo_id],
        ):
            saved[path, signature, content].append(id_)

        moved, new = [], []
        for c in chunks:
            same = saved[c.path, c.signature, c.content]
            if same:
                moved.append((c.start_line, c.end_line, same.pop(0), c.start_line))
            else:
                new.append((repo_id, c.path, c.signature, c.start_line, c.end_line, c.content))

        unused = [id_ for ids in saved.values() for id_ in ids]
        cursor.execute("DELETE FROM code_chunks WHERE id = ANY(%s)", [unused])
        cursor.executemany(
            "UPDATE code_chunks SET start_line = %s, end_line = %s"
            " WHERE id = %s AND start_line <> %s",
            moved,
        )
        cursor.executemany(
            "INSERT INTO code_chunks (repo_id, path, signature, start_line, end_line, content)"
            " VALUES (%s, %s, %s, %s, %s, %s)",
            new,
        )
