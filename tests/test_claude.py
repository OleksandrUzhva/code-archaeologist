"""Check the request to the claude command. The real one is never called."""

import json
import subprocess
import sys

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
    monkeypatch.setenv("GITHUB_TOKEN", "secret")
    monkeypatch.setenv("CLAUDE_CODE_OAUTH_TOKEN", "needed to sign in")
    calls = fake_run(monkeypatch, json.dumps(GOOD))

    claude.chat("", "", {})

    [(command, options)] = calls
    assert command[command.index("--tools") + 1] == ""
    assert "ANTHROPIC_API_KEY" not in options["env"]
    assert "GITHUB_TOKEN" not in options["env"]
    assert "CLAUDE_CODE_OAUTH_TOKEN" in options["env"]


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


def test_text_that_is_read_once_is_not_cached(monkeypatch) -> None:
    calls = fake_run(monkeypatch, json.dumps(GOOD))

    claude.chat("", "", {})

    assert calls[0][1]["env"]["DISABLE_PROMPT_CACHING"] == "1"


def fake_command(monkeypatch, code: str) -> None:
    """Replace the claude command with a small program."""
    monkeypatch.setattr(claude, "build_command", lambda *args: [sys.executable, "-c", code])


def test_conversation_sends_messages_to_one_program(monkeypatch) -> None:
    # It counts the messages, so a program that was started again would answer 1 twice.
    code = f"""
import json, os, sys
good = json.loads({json.dumps(GOOD)!r})
for number, line in enumerate(sys.stdin, start=1):
    text = json.loads(line)["message"]["content"]
    print(json.dumps({{"type": "assistant"}}))
    good["structured_output"] = [number, text, os.environ["FORCE_PROMPT_CACHING_5M"]]
    good["total_cost_usd"] = number * number
    print(json.dumps(good | {{"type": "result"}}), flush=True)
"""
    fake_command(monkeypatch, code)
    talk = claude.Conversation("Be brief", {})

    first, second = talk.send("Почему?"), talk.send("И когда?")
    talk.close()

    assert json.loads(first["text"]) == [1, "Почему?", "1"]
    assert json.loads(second["text"]) == [2, "И когда?", "1"]
    # The program reports 1 and then 4 for both messages together.
    assert (first["price"], second["price"]) == (1, 3)
    assert talk.process.poll() is not None


@pytest.mark.parametrize(
    "code, message",
    [
        ("import sys; sys.stdin.readline(); sys.exit('Not logged in')", "Not logged in"),
        ("import time; time.sleep(60)", "no answer in 0.5 seconds"),
    ],
)
def test_failures_of_a_conversation_are_explained(monkeypatch, code, message) -> None:
    fake_command(monkeypatch, code)
    monkeypatch.setattr(claude, "TIMEOUT", 0.5 if "sleep" in code else 20)
    talk = claude.Conversation("", {})

    with pytest.raises(claude.ClaudeError, match=message):
        talk.send("Why?")
    talk.close()


def test_conversation_without_the_command_is_explained(monkeypatch) -> None:
    monkeypatch.setattr(claude, "build_command", lambda *args: ["no-such-command"])

    with pytest.raises(claude.ClaudeError, match="not installed"):
        claude.Conversation("", {})


def test_another_model_can_be_chosen(monkeypatch) -> None:
    calls = fake_run(monkeypatch, json.dumps(GOOD))

    claude.chat("", "", {})
    claude.chat("", "", {}, model="haiku")

    models = [command[command.index("--model") + 1] for command, _ in calls]
    assert models == ["sonnet", "haiku"]
