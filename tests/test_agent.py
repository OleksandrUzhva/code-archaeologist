import subprocess
from pathlib import Path

import pytest

from archaeologist import agent

ASK_BLAME = {
    "role": "assistant",
    "content": "",
    "tool_calls": [
        {"function": {"name": "get_blame", "arguments": {"file": "app.py", "line": 2}}},
    ],
}


def say(text: str) -> dict:
    return {"role": "assistant", "content": text}


def fake_model(monkeypatch: pytest.MonkeyPatch, replies: list[dict], done: str = "stop") -> list:
    """Replace the model with prepared replies and record every conversation it gets."""
    sent = []
    left = iter(replies)

    def send(body: dict, timeout: int) -> dict:
        # The agent keeps adding to the same list, so remember how it looks now.
        sent.append(list(body["messages"]))
        return {"message": next(left), "done_reason": done}

    monkeypatch.setattr(agent, "send", send)
    return sent


def git(repo: Path, *args: str, author: str = "Ann") -> str:
    settings = ["-c", f"user.name={author}", "-c", "user.email=test@example.com"]
    settings += ["-c", "commit.gpgsign=false"]
    result = subprocess.run(
        ["git", "-C", str(repo), *settings, *args], check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


@pytest.fixture
def repo(tmp_path: Path) -> Path:
    """Two commits of different people: the second one changes only line 2."""
    git(tmp_path, "init")
    (tmp_path / "app.py").write_text("first\nsecond\n")
    git(tmp_path, "add", ".")
    git(tmp_path, "commit", "-m", "Start", author="Ann")
    (tmp_path / "app.py").write_text("first\nchanged\n")
    git(tmp_path, "commit", "-a", "-m", "Change", author="Bob")
    return tmp_path


def test_blame_finds_the_last_commit_of_the_line(repo: Path) -> None:
    first, second = agent.get_blame(str(repo), "app.py", 1), agent.get_blame(str(repo), "app.py", 2)

    assert f"commit {git(repo, 'rev-parse', '--short', 'HEAD~1')}, author Ann, date " in first
    assert f"commit {git(repo, 'rev-parse', '--short', 'HEAD')}, author Bob, date " in second


def test_result_of_the_tool_goes_back_to_the_model(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent = fake_model(monkeypatch, [ASK_BLAME, say("Bob changed it.")])

    assert agent.investigate("Who changed line 2 of app.py?", str(repo)) == "Bob changed it."

    system, question, request, result = sent[1]
    assert system["role"] == "system"
    assert question == {"role": "user", "content": "Who changed line 2 of app.py?"}
    assert request == ASK_BLAME
    assert result["role"] == "tool"
    assert result["tool_name"] == "get_blame"
    assert "author Bob" in result["content"]


def test_answer_without_tools_ends_the_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = fake_model(monkeypatch, [say("Hello.")])

    assert agent.investigate("Hi", "unused") == "Hello."
    assert len(sent) == 1


def test_agent_stops_when_the_model_only_asks_for_tools(
    repo: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent = fake_model(monkeypatch, [ASK_BLAME] * (agent.MAX_STEPS + 1))

    with pytest.raises(agent.AgentError, match="did not answer in 5 steps"):
        agent.investigate("Who?", str(repo))
    assert len(sent) == agent.MAX_STEPS


def test_empty_answer_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_model(monkeypatch, [say(" \n")])

    with pytest.raises(agent.AgentError, match="empty answer"):
        agent.investigate("Who?", "unused")


def test_cut_off_answer_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_model(monkeypatch, [say("Bob cha")], done="length")

    with pytest.raises(agent.AgentError, match="cut off"):
        agent.investigate("Who?", "unused")


def test_unknown_tool_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    call = {"function": {"name": "delete_file", "arguments": {"file": "app.py"}}}
    fake_model(monkeypatch, [{"role": "assistant", "content": "", "tool_calls": [call]}])

    with pytest.raises(agent.AgentError, match="unknown tool: delete_file"):
        agent.investigate("Who?", "unused")
