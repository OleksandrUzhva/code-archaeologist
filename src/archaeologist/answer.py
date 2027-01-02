"""Answer a question about the history and tie every statement to its source."""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from pydantic import BaseModel, Field

from archaeologist.context import Source, collect
from archaeologist.llm import DEFAULT_MODEL, chat
from archaeologist.rewrite import rewrite
from archaeologist.saved import Saving, get_reply
from archaeologist.tracing import trace

PROMPT_FILE = Path(__file__).parent / "prompts" / "answer_question.md"

# A shorter quote, such as one word, can be found in almost any text.
MIN_QUOTE_CHARS = 10

# A person sees it under a statement from an issue or from a pull request that was not merged.
NOTE = "NOTE: nobody has accepted this text, anybody could have written it"


class Claim(BaseModel):
    """One statement of the answer. The model first finds a quote and then writes the text."""

    source: str
    quote: str
    text: str


class Answer(BaseModel):
    """What the model returns. It decides at the end whether the claims answer the question."""

    claims: list[Claim] = Field(max_length=3)
    answered: bool


@dataclass
class Statement:
    text: str
    quote: str
    source: Source
    # Whether the quote is really in the source. It does not prove that the text is right.
    quote_found: bool


@dataclass
class Reply:
    # An empty list means that the sources do not answer the question.
    statements: list[Statement]
    sources: list[Source]
    # When the model wrote the answer, if it was saved before. None means just now.
    saved_at: datetime | None = None


def answer_question(
    question: str,
    model: str = DEFAULT_MODEL,
    repo: str | None = None,
    saving: Saving | None = None,
) -> Reply:
    """Collect the sources for the question and answer from them."""
    with trace("ask", "agent", input=question, metadata={"repository": repo}) as note:
        with trace("rewrite the question", "span"):
            queries = rewrite(question, model, repo, saving)
        sources = collect(question, queries, repo)
        statements, saved_at = [], None
        if sources:
            statements, saved_at = find_answer(question, sources, model, saving)
        note(output=describe_answer(statements))
    return Reply(statements, sources, saved_at)


def describe_answer(statements: list[Statement]) -> str:
    """Return the answer as one text, or say that there is none."""
    return " ".join(statement.text for statement in statements) or "The sources give no answer"


def answer_from(
    question: str, sources: list[Source], model: str = DEFAULT_MODEL
) -> list[Statement]:
    """Ask the model to answer the question from these sources and check its quotes."""
    statements, _ = find_answer(question, sources, model)
    return statements


def find_answer(
    question: str, sources: list[Source], model: str, saving: Saving | None = None
) -> tuple[list[Statement], datetime | None]:
    """Take the saved answer from the same sources or ask the model, and say when it was saved."""
    rules = PROMPT_FILE.read_text(encoding="utf-8").strip()
    prompt, schema = build_prompt(question, sources), build_schema(sources)

    def parse(text: str) -> list[Statement]:
        return read_statements(text, sources)

    with trace("answer", "span"):
        return get_reply(saving, chat, parse, rules, prompt, schema, model)


def read_statements(text: str, sources: list[Source]) -> list[Statement]:
    """Tie every claim of the model to its source and check the quotes."""
    answer = Answer.model_validate_json(text)
    if not answer.answered:
        return []
    by_label = {source.label: source for source in sources}
    statements = []
    for claim in answer.claims:
        if claim.source not in by_label:
            raise ValueError(f"The model refers to an unknown source: {claim.source}")
        source = by_label[claim.source]
        found = has_quote(source.text, claim.quote)
        statements.append(Statement(claim.text, claim.quote, source, found))
    return statements


def build_prompt(question: str, sources: list[Source]) -> str:
    """Put the sources and the question into one text for the model."""
    texts = [source.text for source in sources]
    return "\n\n".join([*texts, f"Question: {question}"])


def build_schema(sources: list[Source]) -> dict:
    """Let the model choose only from the given sources, so it cannot make one up."""
    schema = Answer.model_json_schema()
    labels = [source.label for source in sources]
    schema["$defs"]["Claim"]["properties"]["source"]["enum"] = labels
    return schema


def has_quote(text: str, quote: str) -> bool:
    """Check that the quote is in the text. Case, spaces and line breaks do not matter."""
    quote = simplify(quote)
    return len(quote) >= MIN_QUOTE_CHARS and quote in simplify(text)


def simplify(text: str) -> str:
    return " ".join(text.lower().split()).strip("\"'`. ")
