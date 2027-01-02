"""Turn a question into search queries in the words that developers of the project use."""

from pathlib import Path

from pydantic import BaseModel, Field

from archaeologist import db
from archaeologist.llm import DEFAULT_MODEL, chat
from archaeologist.saved import Saving, get_reply

PROMPT_FILE = Path(__file__).parent / "prompts" / "rewrite_question.md"


class Queries(BaseModel):
    queries: list[str] = Field(min_length=1, max_length=3)


def rewrite(
    question: str,
    model: str = DEFAULT_MODEL,
    repo: str | None = None,
    saving: Saving | None = None,
) -> list[str]:
    """Return from one to three queries. They can be wrong, so search for the question as well."""
    if repo:
        names = [repo]
    else:
        with db.connect() as conn:
            rows = conn.execute("SELECT name FROM repositories ORDER BY name").fetchall()
        names = [name for (name,) in rows]
    rules = PROMPT_FILE.read_text(encoding="utf-8").strip()
    # The name tells the model which terms to use: the same thing has another name elsewhere.
    text = f"Repository: {', '.join(names)}\nQuestion: {question}"
    schema = Queries.model_json_schema()
    parse = Queries.model_validate_json
    reply, _ = get_reply(saving, chat, parse, rules, text, schema, model)
    return reply.queries
