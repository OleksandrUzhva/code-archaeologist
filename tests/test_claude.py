"""Check the request to the claude command. The real one is never called."""

import json
import subprocess

import pytest

from archaeologist import claude, llm

GOOD = {
    "is_error": False,
    "structured_output": {"answer": "Да"},
    "usage": {
        "input_tokens": 2,
        "cache_creation_input_tokens": 100,
        "cache_read_input_tokens": 10,
        "output_tokens": 5,
    },
    "total_cost_usd": 0.0005,
}


def fake_run(monkeypatch, stdout: str = "", stderr: str = "") -> list:
    calls = []

    def run(command, **options):
        calls.append((command, options))
        return subprocess.CompletedProcess(command, 0, stdout, stderr)

    monkeypatch.setattr(subprocess, "run", run)
    return calls


def test_answer_has_the_same_format_as_the_local_model(monkeypatch) -> None:
    calls = fake_run(monkeypatch, json.dumps(GOOD))

    reply = llm.chat("Be brief", "Why?", {"type": "object"}, "claude")

    assert json.loads(reply["text"]) == {"answer": "Да"}
    assert (reply["input_tokens"], reply["output_tokens"]) == (112, 5)
    assert (reply["written_tokens"], reply["cached_tokens"], reply["price"]) == (100, 10, 0.0005)
    [(command, options)] = calls
    assert options["input"] == "Why?"
    assert command[command.index("--system-prompt") + 1] == "Be brief"


def test_claude_gets_no_tools_and_no_paid_key(monkeypatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "secret")
    calls = fake_run(monkeypatch, json.dumps(GOOD))

    claude.chat("", "", {})

    [(command, options)] = calls
    assert command[command.index("--tools") + 1] == ""
    assert "ANTHROPIC_API_KEY" not in options["env"]


@pytest.mark.parametrize(
    "stdout, stderr, message",
    [
        (json.dumps({"is_error": True, "result": "Not logged in"}), "", "Not logged in"),
        (json.dumps({"is_error": False, "subtype": "error_max"}), "", "error_max"),
        ("", "unknown option", "unknown option"),
    ],
)
def test_failures_are_explained(monkeypatch, stdout, stderr, message) -> None:
    fake_run(monkeypatch, stdout, stderr)

    with pytest.raises(claude.ClaudeError, match=message):
        claude.chat("", "", {})


@pytest.mark.parametrize(
    "error, message",
    [
        (FileNotFoundError(), "not installed"),
        (subprocess.TimeoutExpired("claude", 180), "no answer in 180 seconds"),
    ],
)
def test_missing_or_slow_command_is_explained(monkeypatch, error, message) -> None:
    def run(*args, **options):
        raise error

    monkeypatch.setattr(subprocess, "run", run)

    with pytest.raises(claude.ClaudeError, match=message):
        claude.chat("", "", {})
