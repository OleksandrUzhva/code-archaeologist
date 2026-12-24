"""Score how well texts answer a question with a local model through llama-server."""

import httpx2

from archaeologist.ask import send

URL = "http://localhost:8081/v1/rerank"

# The time grows with the length, and the beginning usually tells what the text is about.
MAX_CHARS = 2000


class RerankerError(Exception):
    """The reranker did not answer, so the best order is unknown."""


def score(question: str, texts: list[str]) -> list[float]:
    """Return one score per text, in the same order. The bigger, the better the answer.

    The model reads the question together with every text, so nothing can be prepared in advance.
    """
    if not texts:
        return []
    body = {"query": question, "documents": [text[:MAX_CHARS] for text in texts]}
    try:
        data = send(body, timeout=120, url=URL)
    except httpx2.HTTPError as error:
        raise RerankerError(str(error)) from error
    # The server can return the texts in another order, the index tells which one it is.
    scores = {item["index"]: item["relevance_score"] for item in data["results"]}
    return [scores[index] for index in range(len(texts))]
