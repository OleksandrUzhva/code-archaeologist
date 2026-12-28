"""Check the order of the roles and what they share. The real model is never called."""

import json
import threading

import pytest

from archaeologist import team
from archaeologist.agent import Investigation


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list:
    """Replace the investigator and record the tasks it gets."""
    tasks = []

    def investigate(question: str, path: str, model: str) -> Investigation:
        assert (path, model) == ("/flask", "local")
        main, task = question.split("\n")
        assert main == "Main question: Why?"
        tasks.append(task.removeprefix("Your part of the work: "))
        return Investigation(f"finding {len(tasks)}", True, 1000, 100)

    monkeypatch.setattr(team, "investigate", investigate)
    return tasks


def fake_chat(monkeypatch: pytest.MonkeyPatch, enough: bool, missing: str) -> list:
    """Replace the other roles with prepared replies and record what they get."""
    replies = {
        "Plan": {"tasks": ["follow the links", "search by topic"]},
        "Review": {"reason": "Because.", "enough": enough, "missing": missing},
        "Explanation": {"answer": "It is faster."},
    }
    sent = []

    def chat(system: str, user: str, schema: dict, model: str) -> dict:
        sent.append((schema["title"], user))
        text = json.dumps(replies[schema["title"]])
        return {"text": text, "input_tokens": 10, "output_tokens": 1}

    monkeypatch.setattr(team, "chat", chat)
    return sent


def test_enough_findings_go_straight_to_the_writer(monkeypatch, calls) -> None:
    sent = fake_chat(monkeypatch, enough=True, missing="")

    state = team.investigate_together("Why?", "/flask", "local")

    assert state["answer"] == "It is faster."
    assert calls == ["follow the links", "search by topic"]
    everything = "Question: Why?\n\nFindings:\nfinding 1\n\nfinding 2"
    assert sent == [
        ("Plan", "Question: Why?"),
        ("Review", everything),
        ("Explanation", everything),
    ]


def test_critic_sends_an_investigator_once_more(monkeypatch, calls) -> None:
    sent = fake_chat(monkeypatch, enough=False, missing="find the merged change")

    state = team.investigate_together("Why?", "/flask", "local")

    assert calls == ["follow the links", "search by topic", "find the merged change"]
    # The new finding is added to the old ones and does not replace them.
    assert state["findings"] == ["finding 1", "finding 2", "finding 3"]
    assert [role for role, _ in sent] == ["Plan", "Review", "Explanation"]
    assert "finding 1\n\nfinding 2\n\nfinding 3" in sent[-1][1]


def test_critic_without_a_task_does_not_send_anyone(monkeypatch, calls) -> None:
    fake_chat(monkeypatch, enough=False, missing=" ")

    assert team.investigate_together("Why?", "/flask", "local")["answer"] == "It is faster."
    assert len(calls) == 2


def test_tokens_of_all_roles_are_counted(monkeypatch, calls) -> None:
    fake_chat(monkeypatch, enough=False, missing="find the merged change")

    state = team.investigate_together("Why?", "/flask", "local")

    assert (state["input_tokens"], state["output_tokens"]) == (3030, 303)


def test_investigators_work_at_the_same_time(monkeypatch) -> None:
    fake_chat(monkeypatch, enough=True, missing="")
    second_is_done = threading.Event()

    def investigate(question: str, path: str, model: str) -> Investigation:
        if "follow the links" in question:
            # One after another, the second would never start and this wait would fail.
            assert second_is_done.wait(timeout=10)
            return Investigation("links", True, 1000, 100)
        second_is_done.set()
        return Investigation("topic", True, 1000, 100)

    monkeypatch.setattr(team, "investigate", investigate)

    state = team.investigate_together("Why?", "/flask", "claude")

    # The order is the one of the tasks, not of the finish, so it does not change between runs.
    assert state["findings"] == ["links", "topic"]


def test_local_model_gets_one_task_at_a_time(monkeypatch) -> None:
    fake_chat(monkeypatch, enough=True, missing="")
    busy = threading.Lock()

    def investigate(question: str, path: str, model: str) -> Investigation:
        assert busy.acquire(blocking=False)
        # Give the other investigator a chance to start too early.
        threading.Event().wait(0.1)
        busy.release()
        return Investigation("finding", True, 1000, 100)

    monkeypatch.setattr(team, "investigate", investigate)

    assert len(team.investigate_together("Why?", "/flask", "local")["findings"]) == 2
