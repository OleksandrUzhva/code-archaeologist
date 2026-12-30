"""Investigate a question step by step: the model asks for tools, this code runs them."""

import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass

import psycopg

from archaeologist import claude
from archaeologist.ask import MAX_TOKENS, MODEL, send
from archaeologist.git_history import repository_name
from archaeologist.llm import DEFAULT_MODEL, MODEL_NAMES, describe_usage
from archaeologist.run_log import RunLog
from archaeologist.tools import DESCRIPTIONS, FUNCTIONS, Repository, cut
from archaeologist.tracing import trace

SYSTEM = (
    "You investigate the history of a code repository. "
    "Use the tools to find facts, do not guess. "
    "A commit often does not explain the reason. Then follow its links to the pull request "
    "and to the issue until you find the reason. "
    "Answer briefly, in the language of the question, and name the commit, the pull request "
    "and the issue that you used. If the history does not explain the reason, say so."
)

# Every step sends the whole conversation again, so the price grows faster than the number of
# steps. A usual question takes 4 or 5 steps and about 12 000 tokens.
MAX_STEPS = 8
MAX_INPUT_TOKENS = 40_000
MAX_RESULT_CHARS = 4000

LAST_REQUEST = (
    "The limit is reached, you cannot use the tools any more. Answer the question from what you "
    "have already found. If the reason is not there, say so and do not guess."
)

# The conversation grows with every step and does not fit into the usual 4096 tokens.
CONTEXT_TOKENS = 8192

# Claude is called through a command that has no field for tools, so it fills in a form.
NO_TOOL = "none"
STEP_RULES = f"""

You get the conversation so far as JSON. Choose only the next step.
To use a tool, give its name and arguments and leave the answer empty. You will get the result next.
When you know enough, set the tool to "{NO_TOOL}", leave the arguments empty and write the answer.

Tools:
"""


class AgentError(Exception):
    """The agent stopped without an answer."""


@dataclass
class Turn:
    """One message of the model and what it cost."""

    message: dict
    input_tokens: int
    output_tokens: int
    written_tokens: int = 0
    cached_tokens: int = 0
    # Dollars, None means that the model is free.
    price: float | None = None


@dataclass
class Investigation:
    answer: str
    # False means that a limit stopped the search, so something important can be missing.
    complete: bool
    input_tokens: int
    output_tokens: int


def investigate(
    question: str, path: str, model: str = DEFAULT_MODEL, log: RunLog | None = None
) -> Investigation:
    """Repeat "the model asks, the tool runs" until the model answers or a limit is reached.

    The path is the folder with the local copy of the repository.
    """
    write = log.write if log else lambda event, **details: None
    write("start", question=question, path=path, model=model)
    try:
        with trace("investigation", "agent", input=question, metadata={"path": path}) as note:
            found = follow_the_steps(question, path, model, write)
            note(output=found.answer, metadata={"complete": found.complete})
    except Exception as error:
        # The log only notes the failure, the error goes on to the person.
        write("failure", kind=type(error).__name__, error=str(error))
        raise
    write("end", **asdict(found))
    return found


def follow_the_steps(
    question: str, path: str, model: str, write: Callable[..., None]
) -> Investigation:
    repo = Repository(path, repository_name(path))
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    turns = []

    def ask_model(tools: list[dict]) -> dict:
        # The model remembers nothing, so every request has the whole conversation.
        started = time.monotonic()
        with trace("model", "generation", input=messages, model=MODEL_NAMES[model]) as note:
            turn = MODELS[model](messages, tools)
            note(output=turn.message, **describe_usage(**asdict(turn)))
        turns.append(turn)
        messages.append(turn.message)
        write("model", step=len(turns), seconds=get_seconds(started), **asdict(turn))
        return turn.message

    complete = False
    while len(turns) < MAX_STEPS and sum(turn.input_tokens for turn in turns) < MAX_INPUT_TOKENS:
        reply = ask_model(DESCRIPTIONS)
        if not reply.get("tool_calls"):
            complete = True
            break
        for call in reply["tool_calls"]:
            name, arguments = call["function"]["name"], call["function"]["arguments"]
            started = time.monotonic()
            with trace(name, "tool", input=arguments) as note:
                result = run_tool(repo, name, arguments)
                # The agent goes on after such an error, so it is only a warning.
                failed = result.startswith("Error:")
                note(output=result, level="WARNING" if failed else "DEFAULT")
            messages.append({"role": "tool", "tool_name": name, "content": result})
            write(
                "tool",
                step=len(turns),
                seconds=get_seconds(started),
                name=name,
                arguments=arguments,
                result=result,
            )
    if not complete:
        # What is already found is paid for, so let the model use it.
        messages.append({"role": "user", "content": LAST_REQUEST})
        ask_model([])

    answer = turns[-1].message["content"].strip()
    if not answer:
        raise AgentError("The model returned an empty answer")
    return Investigation(
        answer,
        complete,
        sum(turn.input_tokens for turn in turns),
        sum(turn.output_tokens for turn in turns),
    )


def get_seconds(started: float) -> float:
    return round(time.monotonic() - started, 1)


def ask_local(messages: list[dict], tools: list[dict]) -> Turn:
    """Send the conversation with the tools and return the next message of the model."""
    body = {
        "model": MODEL,
        "stream": False,
        "messages": messages,
        "tools": tools,
        "options": {"temperature": 0, "num_predict": MAX_TOKENS, "num_ctx": CONTEXT_TOKENS},
    }
    data = send(body, timeout=300)
    # A cut-off answer comes with status 200, only this field tells it apart.
    if data["done_reason"] == "length":
        raise AgentError(f"The answer was cut off at {MAX_TOKENS} tokens")
    return Turn(data["message"], data["prompt_eval_count"], data["eval_count"])


def ask_claude(messages: list[dict], tools: list[dict]) -> Turn:
    """Do the same with Claude and return its step in the format of the local model."""
    system, *conversation = messages
    rules = system["content"] + STEP_RULES + json.dumps(tools)
    # In JSON a text from an issue cannot pretend to be another message.
    text = json.dumps(conversation, ensure_ascii=False)
    reply = claude.chat(rules, text, build_step_schema(tools))
    step = json.loads(reply["text"])
    message = {"role": "assistant", "content": step["answer"]}
    if step["tool"] != NO_TOOL:
        call = {"function": {"name": step["tool"], "arguments": step["arguments"]}}
        message = {"role": "assistant", "content": "", "tool_calls": [call]}
    cost = {name: value for name, value in reply.items() if name != "text"}
    return Turn(message, **cost)


MODELS = {"local": ask_local, "claude": ask_claude}


def build_step_schema(tools: list[dict]) -> dict:
    """Describe the form for the next step. Without tools only an answer is possible."""
    names = [tool["function"]["name"] for tool in tools]
    return {
        "type": "object",
        "properties": {
            "tool": {"type": "string", "enum": [*names, NO_TOOL]},
            "arguments": {"type": "object"},
            "answer": {"type": "string"},
        },
        "required": ["tool", "arguments", "answer"],
        "additionalProperties": False,
    }


def run_tool(repo: Repository, name: str, arguments: dict) -> str:
    """Run the tool that the model asked for.

    A mistake of the model comes back to it as text, so that it can try something else. Other
    failures, such as a stopped database, end the investigation: only a person can fix them.
    """
    mistake = find_mistake(name, arguments)
    if mistake:
        return f"Error: {mistake}"
    try:
        result = FUNCTIONS[name](repo, **arguments)
    # Git reports a missing file or line, the database a value that it cannot accept.
    except (ValueError, psycopg.DataError) as error:
        result = f"Error: {error}"
    return cut(result, MAX_RESULT_CHARS)


def find_mistake(name: str, arguments: dict) -> str | None:
    """Compare the request with the description of the tool, None means that it is correct."""
    described = {tool["function"]["name"]: tool["function"] for tool in DESCRIPTIONS}
    if name not in described:
        return f"there is no tool {name}, use one of: {', '.join(described)}"
    parameters = described[name]["parameters"]["properties"]
    if set(arguments) != set(parameters):
        return f"{name} needs exactly these arguments: {', '.join(parameters)}"
    types = {"integer": int, "string": str}
    for key, value in arguments.items():
        expected = parameters[key]["type"]
        if not isinstance(value, types[expected]):
            return f"{key} must be of type {expected}"
    return None
