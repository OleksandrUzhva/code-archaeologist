"""Turn texts into embeddings with a local model through the Ollama HTTP API."""

from archaeologist.ask import send

URL = "http://localhost:11434/api/embed"
MODEL = "qwen3-embedding:0.6b"

QUESTION_TASK = (
    "Given a question about the history of a code repository, "
    "retrieve commits and pull requests that answer it"
)


def embed(texts: list[str]) -> list[list[float]]:
    """Return one embedding per text, in the same order."""
    # A batch of long texts can take more than a minute.
    data = send({"model": MODEL, "input": texts}, timeout=300, url=URL)
    return data["embeddings"]


def embed_question(question: str) -> list[float]:
    """Return the embedding of a search question.

    The model expects an instruction before a question, but not before the texts it searches in.
    """
    return embed([f"Instruct: {QUESTION_TASK}\nQuery:{question}"])[0]
