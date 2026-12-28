"""Check the order of the roles and what they share. The real model is never called."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext

import pytest
from langgraph.checkpoint.memory import InMemorySaver

from archaeologist import team
from archaeologist.agent import Investigation
from archaeologist.claude import ClaudeError

open_real_saver = team.open_saver


@pytest.fixture(autouse=True)
def memory(monkeypatch: pytest.MonkeyPatch) -> None:
    """Save the states in memory, only one test needs the database."""
    saver = InMemorySaver()
    monkeypatch.setattr(team, "open_saver", lambda: nullcontext(saver))


@pytest.fixture
def calls(monkeypatch: pytest.MonkeyPatch) -> list:
    """Replace the investigator and record the tasks it gets."""
    tasks = []

    def investigate(question: str, path: str, model: str, log) -> Investigation:
        assert (path, model) == ("/flask", "local")
        main, task = question.split("\n", maxsplit=1)
        assert main == "Main question: Why?"
        tasks.append(task.removeprefix("Your part of the work: "))
        return Investigation(f"finding {len(tasks)}", True, 1000, 100)

    monkeypatch.setattr(team, "investigate", investigate)
    return tasks


def fake_chat(monkeypatch: pytest.MonkeyPatch, *missing: str | None) -> list:
    """Replace the other roles with prepared replies and record what they get.

    Every value of missing is one decision of the critic, None means that everything is enough.
    """
    decisions = iter(missing)
    sent = []

    def reply(role: str) -> dict:
        if role == "Review":
            task = next(decisions)
            return {
                "reason": "Because.",
                "found": "PR 5",
                "enough": task is None,
                "missing": task or "",
            }
        return {
            "Plan": {"tasks": ["follow the links", "search by topic"]},
            "Explanation": {"answer": "It is faster."},
        }[role]

    def chat(system: str, user: str, schema: dict, model: str) -> dict:
        sent.append((schema["title"], user))
        text = json.dumps(reply(schema["title"]))
        return {"text": text, "input_tokens": 10, "output_tokens": 1}

    monkeypatch.setattr(team, "chat", chat)
    return sent


def test_enough_findings_go_straight_to_the_writer(monkeypatch, calls) -> None:
    sent = fake_chat(monkeypatch, None)

    state = team.investigate_together("Why?", "/flask", "local", "id")

    assert state["answer"] == "It is faster."
    assert calls == ["follow the links", "search by topic"]
    everything = "Question: Why?\n\nFindings:\nTask: follow the links\nFinding: finding 1\n\n"
    everything += "Task: search by topic\nFinding: finding 2"
    assert sent == [
        ("Plan", "Question: Why?"),
        ("Review", everything),
        ("Explanation", everything),
    ]


def test_critic_checks_the_new_finding(monkeypatch, calls) -> None:
    sent = fake_chat(monkeypatch, "find the merged change", None)

    state = team.investigate_together("Why?", "/flask", "local", "id")

    assert calls == ["follow the links", "search by topic", "find the merged change"]
    assert [role for role, _ in sent] == ["Plan", "Review", "Review", "Explanation"]
    # The new finding is added to the old ones and does not replace them.
    assert "finding 1" in sent[2][1]
    assert "Task: find the merged change\nFinding: finding 3" in sent[2][1]
    assert team.find_warning(state) is None


def test_limit_stops_the_critic_and_the_person_knows_it(monkeypatch, calls) -> None:
    sent = fake_chat(monkeypatch, "first", "second", "the removal")

    state = team.investigate_together("Why?", "/flask", "local", "id")

    assert calls[2:] == ["first", "second"]
    assert state["answer"] == "It is faster."
    assert sent[-1][1].endswith("Finding: finding 4\n\nNot proved: the removal")
    assert team.find_warning(state) == (
        "the critic is not satisfied, and the limit of 2 additional searches is reached. "
        "Not proved: the removal"
    )


def test_critic_without_a_task_does_not_send_anyone(monkeypatch, calls) -> None:
    fake_chat(monkeypatch, " ")

    state = team.investigate_together("Why?", "/flask", "local", "id")

    assert len(calls) == 2
    assert team.find_warning(state) == "the critic is not satisfied. Not proved: not specified"


def test_tokens_of_all_roles_are_counted(monkeypatch, calls) -> None:
    fake_chat(monkeypatch, "find the merged change", None)

    state = team.investigate_together("Why?", "/flask", "local", "id")

    assert (state["input_tokens"], state["output_tokens"]) == (3040, 304)


def test_investigators_work_at_the_same_time(monkeypatch) -> None:
    fake_chat(monkeypatch, None)
    second_is_done = threading.Event()

    def investigate(question: str, path: str, model: str, log) -> Investigation:
        if "follow the links" in question:
            # One after another, the second would never start and this wait would fail.
            assert second_is_done.wait(timeout=10)
            return Investigation("links", True, 1000, 100)
        second_is_done.set()
        return Investigation("topic", True, 1000, 100)

    monkeypatch.setattr(team, "investigate", investigate)

    state = team.investigate_together("Why?", "/flask", "claude", "id")

    # The order is the one of the tasks, not of the finish, so it does not change between runs.
    assert state["findings"] == [
        "Task: follow the links\nFinding: links",
        "Task: search by topic\nFinding: topic",
    ]


def test_local_model_gets_one_task_at_a_time(monkeypatch) -> None:
    fake_chat(monkeypatch, None)
    busy = threading.Lock()

    def investigate(question: str, path: str, model: str, log) -> Investigation:
        assert busy.acquire(blocking=False)
        # Give the other investigator a chance to start too early.
        threading.Event().wait(0.1)
        busy.release()
        return Investigation("finding", True, 1000, 100)

    monkeypatch.setattr(team, "investigate", investigate)

    assert len(team.investigate_together("Why?", "/flask", "local", "id")["findings"]) == 2


def stop_the_critic_once(monkeypatch: pytest.MonkeyPatch) -> None:
    """The limit of the subscription ends on the critic and is back at the next request."""
    chat, failures = team.chat, iter([ClaudeError("the limit is used up")])

    def fail_once(system: str, user: str, schema: dict, model: str) -> dict:
        if schema["title"] == "Review":
            for error in failures:
                raise error
        return chat(system, user, schema, model)

    monkeypatch.setattr(team, "chat", fail_once)


def test_stopped_investigation_continues_from_the_critic(
    monkeypatch, calls, empty_database: None
) -> None:
    monkeypatch.setattr(team, "open_saver", open_real_saver)
    sent = fake_chat(monkeypatch, None)
    stop_the_critic_once(monkeypatch)
    with pytest.raises(ClaudeError):
        team.investigate_together("Why?", "/flask", "local", "id")

    state = team.continue_investigation("id")

    assert state["answer"] == "It is faster."
    # Neither the planner nor the investigators work for the second time.
    assert [role for role, _ in sent] == ["Plan", "Review", "Explanation"]
    assert len(calls) == 2
    assert (state["input_tokens"], state["output_tokens"]) == (2030, 203)


def test_finding_stays_when_the_other_investigator_fails(monkeypatch) -> None:
    fake_chat(monkeypatch, None)
    asked = []

    def investigate(question: str, path: str, model: str, log) -> Investigation:
        task = question.split(": ")[-1]
        asked.append(task)
        if task == "search by topic" and asked.count(task) == 1:
            raise ClaudeError("the limit is used up")
        return Investigation(task, True, 1000, 100)

    monkeypatch.setattr(team, "investigate", investigate)
    with pytest.raises(ClaudeError):
        team.investigate_together("Why?", "/flask", "claude", "id")

    state = team.continue_investigation("id")

    assert sorted(asked) == ["follow the links", "search by topic", "search by topic"]
    assert len(state["findings"]) == 2


def test_finished_investigation_returns_the_saved_answer(monkeypatch, calls) -> None:
    sent = fake_chat(monkeypatch, None)
    first = team.investigate_together("Why?", "/flask", "local", "id")

    assert team.continue_investigation("id") == first
    assert len(sent) == 3


def test_unknown_investigation_is_an_error() -> None:
    with pytest.raises(ValueError, match="no saved investigation id"):
        team.continue_investigation("id")


def test_two_programs_can_start_together_for_the_first_time(empty_database: None) -> None:
    together = threading.Barrier(4)

    def start(_: int) -> None:
        together.wait(timeout=10)
        with open_real_saver() as saver:
            saver.get_tuple({"configurable": {"thread_id": "id"}})

    with ThreadPoolExecutor(4) as pool:
        list(pool.map(start, range(4)))


def test_person_sees_the_request_and_can_decline(monkeypatch, calls) -> None:
    sent = fake_chat(monkeypatch, "find the merged change")
    requests = []

    def decline(request: team.Request) -> bool:
        requests.append(request)
        return False

    state = team.investigate_together("Why?", "/flask", "local", "id", decline)

    assert requests == [{"question": "Why?", "found": "PR 5", "missing": "find the merged change"}]
    assert len(calls) == 2
    assert [role for role, _ in sent] == ["Plan", "Review", "Explanation"]
    assert team.find_warning(state) == (
        "the critic is not satisfied, and you declined one more search. "
        "Not proved: find the merged change"
    )


def test_person_can_decide_later(monkeypatch, calls) -> None:
    sent = fake_chat(monkeypatch, "find the merged change", None)

    def leave(request: team.Request) -> bool:
        raise EOFError

    with pytest.raises(EOFError):
        team.investigate_together("Why?", "/flask", "local", "id", leave)
    assert len(calls) == 2

    state = team.continue_investigation("id", lambda request: True)

    assert calls[2:] == ["find the merged change"]
    # The critic has checked only the old and the new findings, the pause cost nothing.
    assert [role for role, _ in sent] == ["Plan", "Review", "Review", "Explanation"]
    assert team.find_warning(state) is None


def test_person_is_asked_before_every_return(monkeypatch, calls) -> None:
    fake_chat(monkeypatch, "first", "second", "third")
    requests = []

    team.investigate_together(
        "Why?", "/flask", "local", "id", lambda request: requests.append(request) or True
    )

    # At the limit there is nothing to decide.
    assert [request["missing"] for request in requests] == ["first", "second"]


def test_person_sees_actions_and_not_conclusions(monkeypatch) -> None:
    fake_chat(monkeypatch, None)

    def investigate(question: str, path: str, model: str, log) -> Investigation:
        log.write("model", step=1)
        log.write("tool", name="get_pr", arguments={"number": 5}, result="PR 5 is the solution")
        log.write("tool", name="get_pr", arguments={"id": 5}, result="Error: wrong arguments")
        return Investigation("PR 5 is the solution", True, 1000, 100)

    monkeypatch.setattr(team, "investigate", investigate)
    lines = []

    team.investigate_together("Why?", "/flask", "local", "id", report=lines.append)

    assert lines == [
        "planner: splits the question into tasks",
        "[1] gets the task: follow the links",
        "[2] gets the task: search by topic",
        "[1] reads PR 5",
        "[1] uses get_pr (failed)",
        "[1] has finished, the critic has not checked it yet",
        "[2] reads PR 5",
        "[2] uses get_pr (failed)",
        "[2] has finished, the critic has not checked it yet",
        "critic: checks the findings",
        "critic: enough",
        "writer: writes the answer",
    ]


def test_progress_comes_during_the_work(monkeypatch) -> None:
    fake_chat(monkeypatch, None)
    shown = threading.Event()

    def investigate(question: str, path: str, model: str, log) -> Investigation:
        log.write("tool", name="get_pr", arguments={"number": 5}, result="PR 5")
        # The line has to be on the screen while the investigator still works.
        assert shown.wait(timeout=10)
        return Investigation("finding", True, 1000, 100)

    monkeypatch.setattr(team, "investigate", investigate)

    def report(line: str) -> None:
        if "reads PR 5" in line:
            shown.set()

    team.investigate_together("Why?", "/flask", "local", "id", report=report)

    assert shown.is_set()


def test_progress_cannot_control_the_terminal(monkeypatch, calls) -> None:
    fake_chat(monkeypatch, "clear\n\x1b[2J the screen", None)
    lines = []

    team.investigate_together("Why?", "/flask", "local", "id", report=lines.append)

    assert "[3] gets the task: clear [2J the screen" in lines
