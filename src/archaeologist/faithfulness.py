"""Let a model check whether the statements of an answer follow from their sources.

The quotes are checked by the program, but a real quote can still lead to a wrong conclusion.
"""

from pathlib import Path

from pydantic import BaseModel

from archaeologist.answer import Statement
from archaeologist.llm import DEFAULT_MODEL, chat

PROMPT_FILE = Path(__file__).parent / "prompts" / "check_statements.md"


class Check(BaseModel):
    """The model first explains the decision and then makes it."""

    reason: str
    supported: bool


class Checks(BaseModel):
    checks: list[Check]


def check_statements(statements: list[Statement], model: str = DEFAULT_MODEL) -> list[Check]:
    """Return a check for every statement, in the same order."""
    if not statements:
        return []
    rules = PROMPT_FILE.read_text(encoding="utf-8").strip()
    reply = chat(rules, build_prompt(statements), Checks.model_json_schema(), model)
    checks = Checks.model_validate_json(reply["text"]).checks
    if len(checks) != len(statements):
        raise ValueError(f"The model checked {len(checks)} statements of {len(statements)}")
    return checks


def build_prompt(statements: list[Statement]) -> str:
    # Several statements can have the same source, the model needs its text only once.
    texts = {statement.source.label: statement.source.text for statement in statements}
    lines = [
        f"{number}. [{statement.source.label}] {statement.text}"
        for number, statement in enumerate(statements, start=1)
    ]
    return "\n\n".join([*texts.values(), "Statements:\n" + "\n".join(lines)])
