import json
from contextlib import nullcontext
from threading import Barrier
from uuid import uuid4

import httpx2
import pytest
from langfuse import Langfuse
from langgraph.checkpoint.memory import InMemorySaver
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from opentelemetry.trace import StatusCode

from archaeologist import agent, answer, cli, llm, team, tracing
from archaeologist.context import Source
from archaeologist.run_log import RunLog

ASK_COMMIT = {
    "role": "assistant",
    "content": "",
    "tool_calls": [{"function": {"name": "get_commit", "arguments": {"sha": "abc"}}}],
}
ANSWER = {"role": "assistant", "content": "It is faster."}


@pytest.fixture
def spans(monkeypatch: pytest.MonkeyPatch):
    """Keep the steps in memory instead of sending them, and return a function that reads them."""
    exporter = InMemorySpanExporter()
    client = Langfuse(
        # The library keeps one client for a key, the same key would return a closed one.
        public_key=f"pk-lf-{uuid4().hex}",
        secret_key="sk-lf-test",
        span_exporter=exporter,
        tracer_provider=TracerProvider(),
        mask=tracing.mask,
    )
    monkeypatch.setattr(tracing, "client", client)

    def read() -> list:
        client.flush()
        return sorted(exporter.get_finished_spans(), key=lambda span: span.start_time)

    yield read
    client.shutdown()


def set_keys(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("LANGFUSE_PUBLIC_KEY", "pk-lf-test")
    monkeypatch.setenv("LANGFUSE_SECRET_KEY", "sk-lf-test")


def fake_agent(monkeypatch: pytest.MonkeyPatch, result: str, *replies: dict) -> None:
    turns = iter(agent.Turn(reply, 1000, 20) for reply in replies)
    monkeypatch.setattr(
        agent, "MODELS", {"claude": lambda: nullcontext(lambda messages, tools: next(turns))}
    )
    monkeypatch.setattr(agent, "repository_name", lambda path: "pallets/flask")
    monkeypatch.setattr(agent, "FUNCTIONS", {"get_commit": lambda repo, sha: result})


def test_steps_are_branches_of_the_investigation(monkeypatch, spans) -> None:
    fake_agent(monkeypatch, "faster redirects", ASK_COMMIT, ANSWER)

    agent.investigate("Why?", "/flask", "claude")

    root, *steps = spans()
    assert [span.name for span in (root, *steps)] == [
        "investigation",
        "model",
        "get_commit",
        "model",
    ]
    assert root.parent is None
    assert all(span.parent.span_id == root.context.span_id for span in steps)
    assert root.attributes["langfuse.observation.output"] == "It is faster."
    assert steps[1].attributes["langfuse.observation.output"] == "faster redirects"
    usage = json.loads(steps[0].attributes["langfuse.observation.usage_details"])
    assert usage == {"input": 1000, "output": 20}


def test_mistake_of_the_model_is_marked(monkeypatch, spans) -> None:
    fake_agent(monkeypatch, "Error: no such commit", ASK_COMMIT, ANSWER)

    agent.investigate("Why?", "/flask", "claude")

    tool = next(span for span in spans() if span.name == "get_commit")
    assert tool.attributes["langfuse.observation.level"] == "WARNING"


def test_failed_investigation_is_marked(monkeypatch, spans) -> None:
    empty = {"role": "assistant", "content": ""}
    fake_agent(monkeypatch, "", empty, empty)

    with pytest.raises(agent.AgentError):
        agent.investigate("Why?", "/flask", "claude")

    assert spans()[0].status.status_code == StatusCode.ERROR


def test_secrets_do_not_get_into_the_steps(monkeypatch, spans) -> None:
    monkeypatch.setenv("POSTGRES_PASSWORD", "correct-horse")

    with pytest.raises(ValueError, match="correct-horse"):  # the program itself sees the error
        with tracing.trace(
            "step", "span", input=["correct-horse"], metadata={"a": "correct-horse"}
        ):
            with tracing.trace("inner", "tool") as note:
                note(output={"text": "correct-horse"})
                raise ValueError("no access with correct-horse")

    steps = spans()
    assert len(steps) == 2
    assert all(step.status.status_code == StatusCode.ERROR for step in steps)
    sent = " ".join(step.to_json() for step in steps)
    assert "correct-horse" not in sent
    assert "no access with ***" in sent


def test_team_has_a_branch_for_every_role(monkeypatch, spans) -> None:
    together = Barrier(2, timeout=10)

    def investigate(question: str, path: str, model: str, log) -> agent.Investigation:
        with tracing.trace("get_pr", "tool", input=question):
            # The first two have to be inside their steps at the same moment.
            if "the date" not in question:
                together.wait()
        return agent.Investigation("PR 5", True, 1000, 100)

    decisions = iter([False, True])

    def chat(system: str, user: str, schema: dict, model: str) -> dict:
        form = {
            "Plan": lambda: {"tasks": ["links", "topic"]},
            "Review": lambda: {
                "reason": "",
                "found": "PR 5",
                "enough": next(decisions),
                "missing": "the date",
            },
            "Explanation": lambda: {"answer": "It is faster."},
        }[schema["title"]]()
        return {"text": json.dumps(form), "input_tokens": 10, "output_tokens": 1}

    monkeypatch.setattr(team, "open_saver", lambda: nullcontext(InMemorySaver()))
    monkeypatch.setattr(team, "investigate", investigate)
    monkeypatch.setattr(team, "chat", chat)

    team.investigate_together("Why?", "/flask", "claude", "id")

    found = spans()
    names = {span.context.span_id: span.name for span in found}
    tree = sorted((names[span.parent.span_id], span.name) for span in found if span.parent)
    assert tree == [
        ("investigator 1", "get_pr"),
        ("investigator 2", "get_pr"),
        ("investigator 3", "get_pr"),
        ("team investigation", "critic"),
        ("team investigation", "critic"),
        ("team investigation", "investigator 1"),
        ("team investigation", "investigator 2"),
        ("team investigation", "investigator 3"),
        ("team investigation", "person decides"),
        ("team investigation", "planner"),
        ("team investigation", "writer"),
    ]


def test_ask_shows_what_the_model_got_and_the_grade(monkeypatch, spans) -> None:
    source = Source("PR 5", "Faster redirects", "https://example.com", "Redirects are faster now.")
    claim = {"source": "PR 5", "quote": "Redirects are faster", "text": "It is faster."}
    reply = {"text": json.dumps({"claims": [claim], "answered": True})}
    tokens = {"input_tokens": 1000, "output_tokens": 20}
    monkeypatch.setattr(llm, "MODELS", {"claude": lambda system, user, schema: reply | tokens})
    monkeypatch.setattr(answer, "rewrite", lambda question, model, repo, saving: ["redirect speed"])
    monkeypatch.setattr(answer, "collect", lambda question, queries, repo: [source])

    answer.answer_question("Why?")

    root, *steps = spans()
    assert (root.name, root.parent) == ("ask", None)
    assert root.attributes["langfuse.observation.output"] == "It is faster."
    assert [span.name for span in steps] == ["rewrite the question", "answer", "model"]
    assert steps[2].parent.span_id == steps[1].context.span_id


def test_grade_is_attached_to_the_current_tree(monkeypatch, spans) -> None:
    sent = []
    monkeypatch.setattr(
        tracing.client, "score_current_trace", lambda **details: sent.append(details)
    )

    tracing.score("judge", "wrong", "It names another reason")

    assert (sent[0]["name"], sent[0]["value"]) == ("judge", "wrong")
    assert sent[0]["comment"] == "It names another reason"


def test_grade_without_langfuse_is_ignored() -> None:
    tracing.score("judge", "wrong", "It names another reason")


def test_failed_investigation_is_sent_before_the_command_ends(monkeypatch, tmp_path) -> None:
    events = []

    def fail(*args):
        events.append("fail")
        raise agent.AgentError("The model returned an empty answer")

    monkeypatch.setattr(cli, "create_log", lambda: RunLog(tmp_path / "run.jsonl"))
    monkeypatch.setattr(cli, "investigate", fail)
    monkeypatch.setattr(cli, "start_tracing", lambda: events.append("start"))
    monkeypatch.setattr(cli, "stop_tracing", lambda: events.append("stop"))
    monkeypatch.setattr("sys.argv", ["archaeologist", "investigate", "why?"])

    with pytest.raises(SystemExit):
        cli.main()

    assert events == ["start", "fail", "stop"]


def test_without_keys_nothing_is_sent_and_nobody_is_warned() -> None:
    assert tracing.start_tracing() is None
    assert tracing.client is None


def test_unavailable_langfuse_gives_a_warning(monkeypatch) -> None:
    set_keys(monkeypatch)

    def fail(*args, **kwargs):
        raise httpx2.ConnectError("Connection refused")

    monkeypatch.setattr(tracing.httpx2, "get", fail)

    assert "Langfuse is unavailable" in tracing.start_tracing()
    assert tracing.client is None


def test_without_an_address_steps_go_to_this_computer(monkeypatch) -> None:
    set_keys(monkeypatch)
    monkeypatch.delenv("LANGFUSE_BASE_URL", raising=False)
    created = {}

    def get(url, **kwargs):
        return httpx2.Response(200, request=httpx2.Request("GET", url))

    monkeypatch.setattr(tracing.httpx2, "get", get)
    monkeypatch.setattr(tracing, "client", None)
    monkeypatch.setattr(tracing, "Langfuse", lambda **settings: created.update(settings))

    tracing.start_tracing()

    assert created["base_url"] == "http://localhost:3000"
    assert created["mask"] is tracing.mask


def test_price_and_parts_of_the_input_do_not_overlap(monkeypatch, spans) -> None:
    turn = agent.Turn(ANSWER, 1000, 20, written_tokens=300, cached_tokens=600, price=0.02)
    monkeypatch.setattr(
        agent, "MODELS", {"claude": lambda: nullcontext(lambda messages, tools: turn)}
    )
    monkeypatch.setattr(agent, "repository_name", lambda path: "pallets/flask")

    agent.investigate("Why?", "/flask", "claude")

    model = next(span for span in spans() if span.name == "model")
    assert json.loads(model.attributes["langfuse.observation.usage_details"]) == {
        "input": 100,
        "cache_creation_input_tokens": 300,
        "cache_read_input_tokens": 600,
        "output": 20,
    }
    assert json.loads(model.attributes["langfuse.observation.cost_details"]) == {"total": 0.02}
