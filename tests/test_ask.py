import httpx2
import pytest

from archaeologist import ask


def fake_post(status_code: int, reply: dict, sent: list):
    """Build a replacement for httpx2.post that records the body and returns a fixed reply."""

    def post(url, json, timeout):
        sent.append(json)
        return httpx2.Response(status_code, json=reply, request=httpx2.Request("POST", url))

    return post


def make_reply(text: str, done_reason: str) -> dict:
    return {
        "message": {"role": "assistant", "content": text, "thinking": "Hmm"},
        "done_reason": done_reason,
        "prompt_eval_count": 21,
        "eval_count": 300,
    }


def test_ask_returns_text_and_token_counts(monkeypatch):
    monkeypatch.setattr(httpx2, "post", fake_post(200, make_reply("A snapshot.", "stop"), []))

    assert ask.ask("What is a commit?") == {
        "text": "A snapshot.",
        "input_tokens": 21,
        "output_tokens": 300,
    }


def test_ask_sends_system_rule_before_question(monkeypatch):
    sent = []
    monkeypatch.setattr(httpx2, "post", fake_post(200, make_reply("A snapshot.", "stop"), sent))

    ask.ask("What is a commit?")

    assert sent[0]["messages"] == [
        {"role": "system", "content": "Always answer in Russian."},
        {"role": "user", "content": "What is a commit?"},
    ]
    assert sent[0]["stream"] is False
    assert sent[0]["options"] == {"temperature": 0, "num_predict": ask.MAX_TOKENS}


def test_ask_fails_when_answer_is_cut_off(monkeypatch):
    monkeypatch.setattr(httpx2, "post", fake_post(200, make_reply("", "length"), []))

    with pytest.raises(RuntimeError, match="cut off"):
        ask.ask("What is a commit?")


def test_ask_fails_when_model_is_missing(monkeypatch):
    monkeypatch.setattr(httpx2, "post", fake_post(404, {"error": "model not found"}, []))

    with pytest.raises(httpx2.HTTPStatusError):
        ask.ask("What is a commit?")


def test_estimate_cost_uses_different_prices_for_input_and_output():
    assert ask.estimate_cost(1_000_000, 0) == pytest.approx(0.10)
    assert ask.estimate_cost(0, 1_000_000) == pytest.approx(0.50)


def test_chat_with_schema_limits_format_and_turns_reasoning_off(monkeypatch):
    sent = []
    monkeypatch.setattr(httpx2, "post", fake_post(200, make_reply("{}", "stop"), sent))

    ask.chat("rule", "question", schema={"type": "object"})

    assert sent[0]["format"] == {"type": "object"}
    assert sent[0]["think"] is False
