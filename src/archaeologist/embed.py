"""Turn texts into embeddings with a local model through the Ollama HTTP API."""

from archaeologist.ask import send

URL = "http://localhost:11434/api/embed"
MODEL = "qwen3-embedding:0.6b"


def embed(texts: list[str]) -> list[list[float]]:
    """Return one embedding per text, in the same order."""
    # A batch of long texts can take more than a minute.
    data = send({"model": MODEL, "input": texts}, timeout=300, url=URL)
    return data["embeddings"]
