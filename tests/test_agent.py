import json
from pathlib import Path

import psycopg
import pytest

from archaeologist import agent, db
from archaeologist.agent import Investigation
from archaeologist.run_log import RunLog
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
        sent.append(body | {"messages": list(body["messages"])})
        return {
            "message": next(left),
            "done_reason": done,
            "prompt_eval_count": 1000,
            "eval_count": 50,
        }

    monkeypatch.setattr(agent, "send", send)
    return sent


def test_result_of_the_tool_goes_back_to_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = fake_model(monkeypatch, [ASK_COMMIT, say("It is faster.")])

    found = agent.investigate("Why?", "/flask", "local")

    assert found == Investigation("It is faster.", True, 2000, 100)
    system, question, request, result = sent[1]["messages"]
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

    assert agent.investigate("Hi", "/flask", "local").answer == "Hello."
    assert len(sent) == 1


def test_agent_answers_from_what_it_found_after_the_last_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(agent, "MAX_STEPS", 2)
    sent = fake_model(monkeypatch, [ASK_COMMIT, ASK_COMMIT, say("I know only the commit.")])

    found = agent.investigate("Why?", "/flask", "local")

    assert found == Investigation("I know only the commit.", False, 3000, 150)
    assert sent[1]["tools"] == agent.DESCRIPTIONS
    assert sent[2]["tools"] == []
    assert sent[2]["messages"][-1] == {"role": "user", "content": agent.LAST_REQUEST}


def test_used_up_tokens_also_end_the_search(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agent, "MAX_INPUT_TOKENS", 1500)
    sent = fake_model(monkeypatch, [ASK_COMMIT, ASK_COMMIT, say("Only this.")])

    assert agent.investigate("Why?", "/flask", "local").complete is False
    # The second request starts below the limit and goes over it, the third one is the answer.
    assert len(sent) == 3


def test_model_that_never_answers_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = fake_model(monkeypatch, [ASK_COMMIT] * (agent.MAX_STEPS + 5))

    with pytest.raises(agent.AgentError, match="empty answer"):
        agent.investigate("Why?", "/flask", "local")
    assert len(sent) == agent.MAX_STEPS + 1


def test_long_result_is_cut(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agent, "FUNCTIONS", {"get_commit": lambda repo, sha: "x" * 5000})
    sent = fake_model(monkeypatch, [ASK_COMMIT, say("Fine.")])

    agent.investigate("Why?", "/flask", "local")

    result = sent[1]["messages"][-1]["content"]
    assert result == "x" * 4000 + "... (cut, 5000 characters in total)"


def test_empty_answer_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_model(monkeypatch, [say(" \n"), say("")])

    with pytest.raises(agent.AgentError, match="empty answer"):
        agent.investigate("Why?", "/flask", "local")


def test_cut_off_answer_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_model(monkeypatch, [say("It is fas")], done="length")

    with pytest.raises(agent.AgentError, match="cut off"):
        agent.investigate("Why?", "/flask", "local")


def test_model_sees_its_mistake_and_can_try_again(monkeypatch: pytest.MonkeyPatch) -> None:
    def get_commit(repo: Repository, sha: str) -> str:
        if sha == "abc":
            raise ValueError("no such commit abc")
        return "found"

    monkeypatch.setattr(agent, "FUNCTIONS", {"get_commit": get_commit})
    call = {"function": {"name": "get_commit", "arguments": {"sha": "abd"}}}
    second = {"role": "assistant", "content": "", "tool_calls": [call]}
    sent = fake_model(monkeypatch, [ASK_COMMIT, second, say("It is faster.")])

    assert agent.investigate("Why?", "/flask", "local").answer == "It is faster."
    results = [m["content"] for m in sent[2]["messages"] if m["role"] == "tool"]
    assert results == ["Error: no such commit abc", "found"]


@pytest.mark.parametrize(
    ("name", "arguments", "message"),
    [
        ("delete_file", {"file": "app.py"}, "Error: there is no tool delete_file, use one of: get"),
        ("get_commit", {}, "Error: get_commit needs exactly these arguments: sha"),
        ("get_commit", {"sha": "abc", "x": 1}, "Error: get_commit needs exactly these arguments"),
        ("get_pr", {"number": "abc"}, "Error: number must be of type integer"),
    ],
)
def test_wrong_request_is_explained_to_the_model(name: str, arguments: dict, message: str) -> None:
    repo = Repository("/flask", "pallets/flask")

    assert agent.run_tool(repo, name, arguments).startswith(message)


def test_tool_cannot_change_the_database(migrated_database, monkeypatch) -> None:
    """Even a mistake in the code of a tool must not let a text from an issue do harm."""

    def delete(repo: Repository, number: int) -> str:
        with db.connect() as conn:
            conn.execute("DELETE FROM issues WHERE number = %s", [number])
        return "Deleted"

    monkeypatch.setitem(agent.FUNCTIONS, "get_issue", delete)

    with pytest.raises(psycopg.errors.ReadOnlySqlTransaction):
        agent.run_tool(Repository(".", "example/shop"), "get_issue", {"number": 7})


def test_stopped_database_ends_the_investigation(monkeypatch: pytest.MonkeyPatch) -> None:
    def get_commit(repo: Repository, sha: str) -> str:
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(agent, "FUNCTIONS", {"get_commit": get_commit})
    sent = fake_model(monkeypatch, [ASK_COMMIT, say("I made it up.")])

    with pytest.raises(psycopg.OperationalError):
        agent.investigate("Why?", "/flask", "local")
    assert len(sent) == 1


def fake_claude(monkeypatch: pytest.MonkeyPatch, steps: list[dict]) -> list:
    """Replace Claude with prepared steps and record what it is asked."""
    sent = []
    left = iter(steps)

    def chat(system: str, user: str, schema: dict) -> dict:
        sent.append((system, json.loads(user), schema))
        return {"text": json.dumps(next(left)), "input_tokens": 1, "output_tokens": 1}

    class Conversation:
        def __init__(self, system: str, schema: dict) -> None:
            self.start = (system, schema)

        def send(self, text: str) -> dict:
            return chat(self.start[0], text, self.start[1])

        def close(self) -> None:
            sent.append("closed")

    monkeypatch.setattr(agent.claude, "chat", chat)
    monkeypatch.setattr(agent.claude, "Conversation", Conversation)
    return sent


def test_claude_goes_through_the_same_loop(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = fake_claude(
        monkeypatch,
        [
            {"tool": "get_commit", "arguments": {"sha": "abc"}, "answer": ""},
            {"tool": "none", "arguments": {}, "answer": "It is faster."},
        ],
    )

    found = agent.investigate("Why?", "/flask", "claude")

    assert found == Investigation("It is faster.", True, 2, 2)

    first, second, end = sent
    rules, conversation, schema = second
    assert rules.startswith(agent.SYSTEM)
    assert '"name": "get_issue"' in rules
    assert first[1] == [{"role": "user", "content": "Why?"}]
    # Claude remembers the question and its own request, so it gets only the result.
    [result] = conversation
    assert (result["role"], result["content"]) == ("tool", "abc in /flask of pallets/flask")
    assert schema["properties"]["tool"]["enum"][-1] == "none"
    assert end == "closed"


def test_claude_is_closed_after_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    sent = fake_claude(
        monkeypatch, [{"tool": "get_commit", "arguments": {"sha": "abc"}, "answer": ""}]
    )

    def fail(repo: Repository, sha: str) -> str:
        raise psycopg.OperationalError("connection refused")

    monkeypatch.setattr(agent, "FUNCTIONS", {"get_commit": fail})

    with pytest.raises(psycopg.OperationalError):
        agent.investigate("Why?", "/flask", "claude")
    assert sent[-1] == "closed"


def test_empty_answer_is_asked_for_once_more(monkeypatch: pytest.MonkeyPatch) -> None:
    empty, answer = ({"tool": "none", "arguments": {}, "answer": text} for text in ("", "Faster."))
    sent = fake_claude(monkeypatch, [empty, answer])

    assert agent.investigate("Why?", "/flask", "claude").answer == "Faster."
    assert sent[1][1] == [{"role": "user", "content": agent.EMPTY_REQUEST}]


def test_claude_can_only_answer_after_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(agent, "MAX_STEPS", 1)
    steps = [
        {"tool": "get_commit", "arguments": {"sha": "abc"}, "answer": ""},
        {"tool": "none", "arguments": {}, "answer": "Only the commit is known."},
    ]
    sent = fake_claude(monkeypatch, steps)

    assert agent.investigate("Why?", "/flask", "claude").complete is False

    rules, conversation, schema = sent[1]
    assert "get_commit" not in rules
    # This is a new request, so it needs everything that was found.
    assert [one["role"] for one in conversation] == ["user", "assistant", "tool", "user"]
    assert schema["properties"]["tool"]["enum"] == ["none"]


def read_events(log: RunLog) -> list[dict]:
    return [json.loads(line) for line in log.path.read_text(encoding="utf-8").splitlines()]


def test_log_has_every_step(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_model(monkeypatch, [ASK_COMMIT, say("It is faster.")])
    log = RunLog(tmp_path / "run.jsonl")

    agent.investigate("Why?", "/flask", "local", log)

    start, request, tool, answer, end = read_events(log)
    assert (start["event"], start["question"], start["model"]) == ("start", "Why?", "local")
    assert (request["event"], request["step"], request["message"]) == ("model", 1, ASK_COMMIT)
    assert request["input_tokens"] == 1000
    assert (tool["event"], tool["step"], tool["name"]) == ("tool", 1, "get_commit")
    assert tool["arguments"] == {"sha": "abc"}
    assert tool["result"] == "abc in /flask of pallets/flask"
    assert (answer["event"], answer["step"]) == ("model", 2)
    assert (end["event"], end["answer"], end["complete"]) == ("end", "It is faster.", True)


def test_log_keeps_the_steps_before_a_failure(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_model(monkeypatch, [ASK_COMMIT, say(""), say("")])
    log = RunLog(tmp_path / "run.jsonl")

    with pytest.raises(agent.AgentError):
        agent.investigate("Why?", "/flask", "local", log)

    events = read_events(log)
    # The second empty answer is the end.
    names = [event["event"] for event in events]
    assert names == ["start", "model", "tool", "model", "model", "failure"]
    assert events[-1]["kind"] == "AgentError"
    assert events[-1]["error"] == "The model returned an empty answer"
