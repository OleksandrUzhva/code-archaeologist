"""Investigate a question with four roles: a planner, investigators, a critic and a writer."""

from operator import add
from pathlib import Path
from typing import Annotated, TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from archaeologist.agent import investigate
from archaeologist.llm import DEFAULT_MODEL, chat

PROMPTS = Path(__file__).parent / "prompts"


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
    missing: str
    answer: str
    input_tokens: Annotated[int, add]
    output_tokens: Annotated[int, add]


class Plan(BaseModel):
    tasks: list[str] = Field(min_length=1, max_length=2)


class Review(BaseModel):
    """The model first explains the decision and then makes it."""

    reason: str
    enough: bool
    missing: str


class Explanation(BaseModel):
    answer: str


def plan(state: State) -> dict:
    """Split the question into tasks for the investigators."""
    text = f"Question: {state['question']}"
    form, tokens = ask("plan_investigation.md", text, Plan, state["model"])
    return {"tasks": form.tasks, **tokens}


def research(state: State) -> dict:
    """Do the tasks of the planner one after another."""
    return run_tasks(state, state["tasks"])


def criticize(state: State) -> dict:
    """Decide whether the findings are enough and name what is missing."""
    form, tokens = ask("check_findings.md", describe(state), Review, state["model"])
    return {"enough": form.enough, "missing": form.missing, **tokens}


def research_more(state: State) -> dict:
    """Do the task of the critic."""
    return run_tasks(state, [state["missing"]])


def write(state: State) -> dict:
    """Write the answer from all the findings."""
    form, tokens = ask("write_explanation.md", describe(state), Explanation, state["model"])
    return {"answer": form.answer, **tokens}


def choose_next(state: State) -> str:
    """Choose the role after the critic."""
    # Without a task an investigator would have nothing to look for.
    if state["enough"] or not state["missing"].strip():
        return "write"
    return "research_more"


def build_team():
    """Connect the roles. The order of work is described only here."""
    graph = StateGraph(State)
    for role in (plan, research, criticize, research_more, write):
        graph.add_node(role.__name__, role)
    graph.add_edge(START, "plan")
    graph.add_edge("plan", "research")
    graph.add_edge("research", "criticize")
    graph.add_conditional_edges("criticize", choose_next, ["research_more", "write"])
    graph.add_edge("research_more", "write")
    graph.add_edge("write", END)
    return graph.compile()


def investigate_together(question: str, path: str, model: str = DEFAULT_MODEL) -> State:
    """Run the team and return the final state with the answer and the findings."""
    return build_team().invoke({"question": question, "path": path, "model": model})


def run_tasks(state: State, tasks: list[str]) -> dict:
    found = [
        investigate(
            f"Main question: {state['question']}\nYour part of the work: {task}",
            state["path"],
            state["model"],
        )
        for task in tasks
    ]
    return {
        "findings": [one.answer for one in found],
        "input_tokens": sum(one.input_tokens for one in found),
        "output_tokens": sum(one.output_tokens for one in found),
    }


def describe(state: State) -> str:
    findings = "\n\n".join(state["findings"])
    return f"Question: {state['question']}\n\nFindings:\n{findings}"


def ask[Form: BaseModel](
    prompt: str, text: str, form: type[Form], model: str
) -> tuple[Form, dict[str, int]]:
    """Send one request with the prompt of a role, return the filled form and its price."""
    rules = (PROMPTS / prompt).read_text(encoding="utf-8").strip()
    reply = chat(rules, text, form.model_json_schema(), model)
    tokens = {key: reply[key] for key in ("input_tokens", "output_tokens")}
    return form.model_validate_json(reply["text"]), tokens
