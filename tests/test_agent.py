import pytest

from archaeologist import agent
from archaeologist.tools import Repository

ASK_COMMIT = {
    "role": "assistant",
    "content": "",
    "tool_calls": [{"function": {"name": "get_commit", "arguments": {"sha": "abc"}}}],
}


def say(text: str) -> dict:
    return {"role": "assistant", "content": text}


@pytest.fixture(autouse=True)
def fake_tool(monkeypatch: pytest.MonkeyPatch) -> None:
    """Replace the repository and the tool, they have their own tests."""

    def get_commit(repo: Repository, sha: str) -> str:
        return f"{sha} in {repo.path} of {repo.name}"

    monkeypatch.setattr(agent, "repository_name", lambda path: "pallets/flask")
    monkeypatch.setattr(agent, "FUNCTIONS", {"get_commit": get_commit})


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


def test_result_of_the_tool_goes_back_to_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = fake_model(monkeypatch, [ASK_COMMIT, say("It is faster.")])

    assert agent.investigate("Why?", "/flask") == "It is faster."

    system, question, request, result = sent[1]
    assert system["role"] == "system"
    assert question == {"role": "user", "content": "Why?"}
    assert request == ASK_COMMIT
    assert result == {
        "role": "tool",
        "tool_name": "get_commit",
        "content": "abc in /flask of pallets/flask",
    }


def test_answer_without_tools_ends_the_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = fake_model(monkeypatch, [say("Hello.")])

    assert agent.investigate("Hi", "/flask") == "Hello."
    assert len(sent) == 1


def test_agent_stops_when_the_model_only_asks_for_tools(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = fake_model(monkeypatch, [ASK_COMMIT] * (agent.MAX_STEPS + 1))

    with pytest.raises(agent.AgentError, match="did not answer in 8 steps"):
        agent.investigate("Why?", "/flask")
    assert len(sent) == agent.MAX_STEPS


def test_empty_answer_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_model(monkeypatch, [say(" \n")])

    with pytest.raises(agent.AgentError, match="empty answer"):
        agent.investigate("Why?", "/flask")


def test_cut_off_answer_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_model(monkeypatch, [say("It is fas")], done="length")

    with pytest.raises(agent.AgentError, match="cut off"):
        agent.investigate("Why?", "/flask")


def test_unknown_tool_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    call = {"function": {"name": "delete_file", "arguments": {"file": "app.py"}}}
    fake_model(monkeypatch, [{"role": "assistant", "content": "", "tool_calls": [call]}])

    with pytest.raises(agent.AgentError, match="unknown tool: delete_file"):
        agent.investigate("Why?", "/flask")
