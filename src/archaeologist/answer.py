"""Answer a question about the history using the records found by the search."""

from pathlib import Path

from pydantic import BaseModel

from archaeologist.ask import chat
from archaeologist.search import Result, search

PROMPT_FILE = Path(__file__).parent / "prompts" / "answer_question.md"

MAX_RECORDS = 5

# The model sees 4096 tokens at once, together with its answer.
# Longer input would be cut without a warning.
MAX_RECORD_CHARS = 1500


class Answer(BaseModel):
    answer: str


def build_prompt(question: str, results: list[Result]) -> str:
    """Put the numbered records with their dates and the question into one text for the model."""
    text = ""
    for number, result in enumerate(results, start=1):
        record = result.text.strip()[:MAX_RECORD_CHARS]
        text += f"Record {number} ({result.date:%Y-%m-%d}): {record}\n"
    text += f"Question: {question}"
    return text


def answer_question(question: str) -> tuple[str, list[Result]]:
    """Return the answer of the model and the records it was given."""
    results = search(question)[:MAX_RECORDS]
    if not results:
        return "", []
    return answer_from(question, results), results


def answer_from(question: str, results: list[Result]) -> str:
    """Ask the model to answer the question from these records."""
    rules = PROMPT_FILE.read_text(encoding="utf-8").strip()
    reply = chat(rules, build_prompt(question, results), schema=Answer.model_json_schema())
    return Answer.model_validate_json(reply["text"]).answer
