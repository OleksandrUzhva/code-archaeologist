"""Investigate a question with four roles: a planner, investigators, a critic and a writer."""

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from operator import add
from pathlib import Path
from typing import Annotated, TypedDict
from uuid import uuid4

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.postgres import PostgresSaver
from langgraph.config import get_stream_writer
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, Send, interrupt
from psycopg.rows import dict_row
from pydantic import BaseModel, Field

from archaeologist import db
from archaeologist.agent import MODEL_NAMES, investigate
from archaeologist.llm import chat
from archaeologist.tracing import trace

PROMPTS = Path(__file__).parent / "prompts"

# Every return costs one more investigator, about 40 seconds and 50 000 tokens with Claude.
MAX_RETURNS = 2

# The progress names actions and not conclusions: the critic has not checked them yet.
ACTIONS = {
    "get_blame": "looks who changed line {line} of {file}",
    "get_commit": "reads commit {sha}",
    "get_pr": "reads PR {number}",
    "get_issue": "reads issue {number}",
    "follow_links": "looks what is linked to {record}",
    "get_file_history": "looks at the history of {file}",
    "read_file": "reads {file}",
    "search_index": "searches for: {query}",
}
MAX_ACTION_CHARS = 150

SETUP_LOCK = 8135  # any number that nothing else in this database uses for a lock
TRY_LOCK = "SELECT pg_try_advisory_lock(%s) AS locked"


class State(TypedDict):
    """Everything the roles share. A role reads it and returns only what it changes.

    A new value replaces the old one. The fields with add keep the old value and add the new
    one to it, otherwise the second investigator would erase the work of the first.
    """

    question: str
    path: str  # the folder with the local copy of the repository
    model: str
    tasks: list[str]
    findings: Annotated[list[str], add]
    enough: bool
    found: str
    missing: str
    allowed: bool  # whether the person agreed to one more search
    returns: Annotated[int, add]  # how many times the critic asked for one more search
    answer: str
    input_tokens: Annotated[int, add]
    output_tokens: Annotated[int, add]


class Task(TypedDict):
    """What one investigator gets. It does not see the work of the others."""

    question: str
    path: str
    model: str
    number: int  # tells apart investigators that work at the same time
    task: str


class Request(TypedDict):
    """What the person has to know to decide about one more search."""

    question: str
    found: str
    missing: str


# Gets the request and returns True to search more, or False to answer from what is found.
Decide = Callable[[Request], bool]
# Gets one line about the progress as soon as something happens.
Report = Callable[[str], None]


class StepReporter:
    """Takes the place of the log of an investigator and shows its steps to the person."""

    def __init__(self, number: int) -> None:
        self.number = number

    def write(self, event: str, **details) -> None:
        if event == "tool":
            text = describe_action(details["name"], details["arguments"])
            failed = " (failed)" if details["result"].startswith("Error:") else ""
            tell(f"[{self.number}] {text}{failed}")


class Plan(BaseModel):
    tasks: list[str] = Field(min_length=1, max_length=2)


class Review(BaseModel):
    """The model first explains the decision and then makes it."""

    reason: str
    found: str
    enough: bool
    missing: str


class Explanation(BaseModel):
    answer: str


def plan(state: State) -> dict:
    """Split the question into tasks for the investigators."""
    tell("planner: splits the question into tasks")
    text = f"Question: {state['question']}"
    form, tokens = ask("planner", "plan_investigation.md", text, Plan, state["model"])
    for number, task in enumerate(form.tasks, start=1):
        tell(f"[{number}] gets the task: {task}")
    return {"tasks": form.tasks, **tokens}


def assign(state: State) -> list[Send]:
    """Start an investigator for every task at the same time, the critic waits for all."""
    return [
        Send("research", make_task(state, number, task))
        for number, task in enumerate(state["tasks"], start=1)
    ]


def research(task: Task) -> dict:
    """Do one task and return one finding, together with the task that it has to fulfil."""
    question = f"Main question: {task['question']}\nYour part of the work: {task['task']}"
    # Investigators work at the same time, so each of them gets a branch of its own.
    with trace(f"investigator {task['number']}", "agent", input=task["task"]) as note:
        found = investigate(question, task["path"], task["model"], StepReporter(task["number"]))
        note(output=found.answer)
    tell(f"[{task['number']}] has finished, the critic has not checked it yet")
    return {
        "findings": [f"Task: {task['task']}\nFinding: {found.answer}"],
        "input_tokens": found.input_tokens,
        "output_tokens": found.output_tokens,
    }


def criticize(state: State) -> dict:
    """Decide whether the findings are enough and name what is missing."""
    tell("critic: checks the findings")
    form, tokens = ask("critic", "check_findings.md", describe(state), Review, state["model"])
    tell("critic: enough" if form.enough else "critic: not enough")
    return {"enough": form.enough, "found": form.found, "missing": form.missing, **tokens}


def ask_person(state: State) -> dict:
    """Stop until a person decides whether one more search is worth its price.

    After the decision this function starts from the beginning, so it must not do anything else.
    """
    request = Request(question=state["question"], found=state["found"], missing=state["missing"])
    return {"allowed": interrupt(request)}


def research_more(state: State) -> dict:
    """Do the task of the critic."""
    number = len(state["findings"]) + 1
    tell(f"[{number}] gets the task: {state['missing']}")
    return {"returns": 1, **research(make_task(state, number, state["missing"]))}


def write(state: State) -> dict:
    """Write the answer from all the findings, also when the critic is not satisfied."""
    tell("writer: writes the answer")
    text = describe(state)
    if not state["enough"]:
        text += f"\n\nNot proved: {state['missing']}"
    form, tokens = ask("writer", "write_explanation.md", text, Explanation, state["model"])
    return {"answer": form.answer, **tokens}


def choose_next(state: State) -> str:
    """Choose the role after the critic."""
    # Without a task an investigator would have nothing to look for.
    if state["enough"] or not state["missing"].strip():
        return "write"
    # The critic could ask for more forever, when the history has no answer.
    if state["returns"] >= MAX_RETURNS:
        return "write"
    return "ask_person"


def follow_the_decision(state: State) -> str:
    return "research_more" if state["allowed"] else "write"


def build_team(saver: BaseCheckpointSaver | None = None):
    """Connect the roles. The order of work is described only here.

    With a saver the state is saved after every role, so a stopped investigation can continue.
    """
    graph = StateGraph(State)
    for role in (plan, research, criticize, ask_person, research_more, write):
        graph.add_node(role.__name__, role)
    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", assign, ["research"])
    graph.add_edge("research", "criticize")
    graph.add_conditional_edges("criticize", choose_next, ["ask_person", "write"])
    graph.add_conditional_edges("ask_person", follow_the_decision, ["research_more", "write"])
    graph.add_edge("research_more", "criticize")
    graph.add_edge("write", END)
    return graph.compile(checkpointer=saver)


@contextmanager
def open_saver() -> Iterator[BaseCheckpointSaver]:
    """Keep the saved states in our database, in a schema of their own.

    The library creates and changes its tables itself, so they stay apart from our migrations.
    """
    with db.connect() as conn:
        conn.autocommit = True  # a state must stay saved when the program stops later
        conn.row_factory = dict_row
        saver = PostgresSaver(conn)
        # Two programs that start for the first time together must not create the tables twice.
        # A plain pg_advisory_lock would block the index that the library creates meanwhile.
        while not conn.execute(TRY_LOCK, [SETUP_LOCK]).fetchone()["locked"]:
            time.sleep(0.1)
        try:
            conn.execute("CREATE SCHEMA IF NOT EXISTS team")
            conn.execute("SET search_path TO team")
            saver.setup()
        finally:
            conn.execute("SELECT pg_advisory_unlock(%s)", [SETUP_LOCK])
        yield saver


def create_id() -> str:
    """Return a short name of an investigation, a person has to type it to continue."""
    return uuid4().hex[:8]


def always_agree(request: Request) -> bool:
    """Decide for scripts, where nobody can answer."""
    return True


def keep_silent(line: str) -> None:
    """Report nothing, for scripts."""


def investigate_together(
    question: str,
    path: str,
    model: str,
    id_: str,
    decide: Decide = always_agree,
    report: Report = keep_silent,
) -> State:
    """Run the team and return the final state with the answer and the findings."""
    # The person can continue from another folder.
    start = {"question": question, "path": str(Path(path).resolve()), "model": model}
    with open_saver() as saver:
        return run_traced(saver, id_, model, question, start, decide, report)


def continue_investigation(
    id_: str, decide: Decide = always_agree, report: Report = keep_silent
) -> State:
    """Do only what is not done yet. A finished investigation returns its saved answer."""
    with open_saver() as saver:
        saved = build_team(saver).get_state({"configurable": {"thread_id": id_}})
        if not saved.values:
            raise ValueError(f"there is no saved investigation {id_}")
        if not saved.next:
            return saved.values
        model, question = saved.values["model"], saved.values["question"]
        return run_traced(saver, id_, model, question, None, decide, report)


def run_traced(
    saver: BaseCheckpointSaver,
    id_: str,
    model: str,
    question: str,
    start: dict | None,
    decide: Decide,
    report: Report,
) -> State:
    """Run the team as one tree of steps. A continued investigation gets a tree of its own."""
    details = {"id": id_, "continued": start is None}
    with trace("team investigation", "agent", input=question, metadata=details) as note:
        state = run(saver, id_, model, start, decide, report)
        note(output=state["answer"])
    return state


def run(
    saver: BaseCheckpointSaver,
    id_: str,
    model: str,
    start: dict | Command | None,
    decide: Decide,
    report: Report,
) -> State:
    """Start the team, or continue from the last saved state when there is nothing to start with."""
    config: dict = {"configurable": {"thread_id": id_}}
    if model == "local":
        # On a usual graphics card a second request only waits for the first and can time out.
        config["max_concurrency"] = 1
    team = build_team(saver)
    while True:
        request = None
        # By default the state is saved in the background, and a sudden stop could lose it.
        events = team.stream(start, config, stream_mode=["custom", "updates"], durability="sync")
        for mode, event in events:
            if mode == "custom":
                report(event)
            elif "__interrupt__" in event:
                request = event["__interrupt__"][0].value
        if request is None:
            return team.get_state(config).values
        # The pause is already saved: without a decision the program can stop here.
        # The time of the person is a separate step, otherwise the team would look slow.
        with trace("person decides", "span", input=request) as note:
            allowed = decide(request)
            note(output=allowed)
        start = Command(resume=allowed)


def find_warning(state: State) -> str | None:
    """Explain why the answer can be incomplete, None means that the critic is satisfied."""
    if state["enough"]:
        return None
    reason = "the critic is not satisfied"
    if state.get("allowed") is False:
        reason += ", and you declined one more search"
    elif state["returns"] >= MAX_RETURNS:
        reason += f", and the limit of {MAX_RETURNS} additional searches is reached"
    return f"{reason}. Not proved: {state['missing'].strip() or 'not specified'}"


def make_task(state: State, number: int, task: str) -> Task:
    return Task(
        question=state["question"],
        path=state["path"],
        model=state["model"],
        number=number,
        task=task,
    )


def tell(line: str) -> None:
    """Send one line about the progress to whoever runs the team."""
    line = " ".join(line.split())
    # The text of a model can have invisible characters that control the terminal.
    get_stream_writer()("".join(char for char in line if char.isprintable()))


def describe_action(tool: str, arguments: dict) -> str:
    """Say in words what the investigator does."""
    try:
        text = ACTIONS[tool].format(**arguments)
    # The model can name a tool or arguments that do not exist.
    except KeyError:
        text = f"uses {tool}"
    return text[:MAX_ACTION_CHARS]


def describe(state: State) -> str:
    findings = "\n\n".join(state["findings"])
    return f"Question: {state['question']}\n\nFindings:\n{findings}"


def ask[Form: BaseModel](
    role: str, prompt: str, text: str, form: type[Form], model: str
) -> tuple[Form, dict[str, int]]:
    """Send one request with the prompt of a role, return the filled form and its price."""
    rules = (PROMPTS / prompt).read_text(encoding="utf-8").strip()
    messages = [{"role": "system", "content": rules}, {"role": "user", "content": text}]
    with trace(role, "generation", input=messages, model=MODEL_NAMES[model]) as note:
        reply = chat(rules, text, form.model_json_schema(), model)
        usage = {"input": reply["input_tokens"], "output": reply["output_tokens"]}
        note(output=reply["text"], usage_details=usage)
    tokens = {key: reply[key] for key in ("input_tokens", "output_tokens")}
    return form.model_validate_json(reply["text"]), tokens
