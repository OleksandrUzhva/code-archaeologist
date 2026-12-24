"""Answer a question about the history using the texts found by the search."""

from pathlib import Path

from pydantic import BaseModel

from archaeologist.ask import chat
from archaeologist.context import Source, collect

PROMPT_FILE = Path(__file__).parent / "prompts" / "answer_question.md"


class Answer(BaseModel):
    answer: str


def build_prompt(question: str, sources: list[Source]) -> str:
    """Put the sources and the question into one text for the model."""
    texts = [source.text for source in sources]
    return "\n\n".join([*texts, f"Question: {question}"])


def answer_question(question: str) -> tuple[str, list[Source]]:
    """Return the answer of the model and the sources it was given."""
    sources = collect(question)
    if not sources:
        return "", []
    return answer_from(question, sources), sources


def answer_from(question: str, sources: list[Source]) -> str:
    """Ask the model to answer the question from these sources."""
    rules = PROMPT_FILE.read_text(encoding="utf-8").strip()
    reply = chat(rules, build_prompt(question, sources), schema=Answer.model_json_schema())
    return Answer.model_validate_json(reply["text"]).answer
