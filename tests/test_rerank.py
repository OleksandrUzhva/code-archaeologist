"""Check that the reranker gets the texts and its scores return in the right order."""

import httpx2
import pytest

from archaeologist import rerank


def test_scores_return_in_the_order_of_texts(monkeypatch) -> None:
    requests = []

    def post(url, json, timeout):
        requests.append((url, json))
        results = [{"index": 1, "relevance_score": 0.5}, {"index": 0, "relevance_score": -11.0}]
        reply = {"results": results}
        return httpx2.Response(200, json=reply, request=httpx2.Request("POST", url))

    monkeypatch.setattr(httpx2, "post", post)

    assert rerank.score("Why?", ["a" * 3000, "short"]) == [-11.0, 0.5]
    assert requests == [
        ("http://localhost:8081/v1/rerank", {"query": "Why?", "documents": ["a" * 2000, "short"]})
    ]


def test_model_is_not_asked_without_texts(monkeypatch) -> None:
    monkeypatch.setattr(rerank, "send", lambda *args, **kwargs: 1 / 0)

    assert rerank.score("Why?", []) == []


def test_unavailable_model_is_not_ignored(monkeypatch) -> None:
    def fail(*args, **kwargs):
        raise httpx2.ConnectError("refused")

    monkeypatch.setattr(rerank, "send", fail)

    with pytest.raises(rerank.RerankerError, match="refused"):
        rerank.score("Why?", ["text"])
