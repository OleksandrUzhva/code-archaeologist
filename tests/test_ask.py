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


def fail_then_answer(failures: list, calls: list):
    """Build a replacement for httpx2.post that raises or returns the failures first."""

    def post(url, json, timeout):
        calls.append(url)
        request = httpx2.Request("POST", url)
        if len(calls) > len(failures):
            return httpx2.Response(200, json=make_reply("A snapshot.", "stop"), request=request)
        failure = failures[len(calls) - 1]
        if isinstance(failure, int):
            return httpx2.Response(failure, request=request)
        raise failure

    return post


@pytest.fixture
def waits(monkeypatch) -> list:
    """Record the pauses between attempts instead of really waiting."""
    pauses = []
    monkeypatch.setattr(ask.send.retry, "sleep", pauses.append)
    return pauses


@pytest.mark.parametrize(
    "failure", [httpx2.ReadTimeout("slow"), httpx2.ConnectError("refused"), 429, 503]
)
def test_temporary_failure_is_repeated(monkeypatch, waits, failure):
    calls = []
    monkeypatch.setattr(httpx2, "post", fail_then_answer([failure], calls))

    assert ask.ask("What is a commit?")["text"] == "A snapshot."
    assert len(calls) == 2


def test_attempts_stop_after_the_third_with_growing_pauses(monkeypatch, waits):
    calls = []
    failures = [httpx2.ReadTimeout("slow")] * 5
    monkeypatch.setattr(httpx2, "post", fail_then_answer(failures, calls))

    with pytest.raises(httpx2.ReadTimeout):
        ask.ask("What is a commit?")
    assert len(calls) == 3
    assert waits == [2, 4]


def test_permanent_failure_is_not_repeated(monkeypatch, waits):
    calls = []
    monkeypatch.setattr(httpx2, "post", fail_then_answer([404], calls))

    with pytest.raises(httpx2.HTTPStatusError):
        ask.ask("What is a commit?")
    assert len(calls) == 1
