import httpx2
import pytest

from archaeologist import ask


def fake_post(status_code: int, reply: dict, sent: list):
    """Build a replacement for httpx2.post that records the body and returns a fixed reply."""

    def post(url, json, timeout):
        sent.append(json)
        return httpx2.Response(status_code, json=reply, request=httpx2.Request("POST", url))

    return post


def test_ask_sends_question_and_returns_answer_text(monkeypatch):
    sent = []
    reply = {"message": {"role": "assistant", "content": "A snapshot.", "thinking": "Hmm"}}
    monkeypatch.setattr(httpx2, "post", fake_post(200, reply, sent))

    assert ask.ask("What is a commit?") == "A snapshot."
    assert sent[0]["messages"] == [{"role": "user", "content": "What is a commit?"}]
    assert sent[0]["stream"] is False


def test_ask_fails_when_model_is_missing(monkeypatch):
    reply = {"error": "model not found"}
    monkeypatch.setattr(httpx2, "post", fake_post(404, reply, []))

    with pytest.raises(httpx2.HTTPStatusError):
        ask.ask("What is a commit?")
