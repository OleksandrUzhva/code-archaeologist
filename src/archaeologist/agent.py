"""Investigate a question step by step: the model asks for tools, this code runs them."""

import json

from archaeologist import claude
from archaeologist.ask import MAX_TOKENS, MODEL, send
from archaeologist.git_history import repository_name
from archaeologist.llm import DEFAULT_MODEL
from archaeologist.tools import DESCRIPTIONS, FUNCTIONS, Repository

SYSTEM = (
    "You investigate the history of a code repository. "
    "Use the tools to find facts, do not guess. "
    "A commit often does not explain the reason. Then follow its links to the pull request "
    "and to the issue until you find the reason. "
    "Answer briefly, in the language of the question, and name the commit, the pull request "
    "and the issue that you used. If the history does not explain the reason, say so."
)

# How many times the model may reply. Without a limit it could ask for tools forever.
MAX_STEPS = 8

# The conversation grows with every step and does not fit into the usual 4096 tokens.
CONTEXT_TOKENS = 8192

# Claude is called through a command that has no field for tools, so it fills in this form.
NO_TOOL = "none"
STEP_SCHEMA = {
    "type": "object",
    "properties": {
        "tool": {"type": "string", "enum": [*FUNCTIONS, NO_TOOL]},
        "arguments": {"type": "object"},
        "answer": {"type": "string"},
    },
    "required": ["tool", "arguments", "answer"],
    "additionalProperties": False,
}
STEP_RULES = f"""

You get the conversation so far as JSON. Choose only the next step.
To use a tool, give its name and arguments and leave the answer empty. You will get the result next.
When you know enough, set the tool to "{NO_TOOL}", leave the arguments empty and write the answer.

Tools:
"""


class AgentError(Exception):
    """The agent stopped without an answer."""


def investigate(question: str, path: str, model: str = DEFAULT_MODEL) -> str:
    """Repeat "the model asks, the tool runs" until the model answers the question.

    The path is the folder with the local copy of the repository.
    """
    repo = Repository(path, repository_name(path))
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    for _ in range(MAX_STEPS):
        # The model remembers nothing, so every request has the whole conversation.
        reply = MODELS[model](messages)
        messages.append(reply)
        calls = reply.get("tool_calls")
        if not calls:
            if not reply["content"].strip():
                raise AgentError("The model returned an empty answer")
            return reply["content"]
        for call in calls:
            name = call["function"]["name"]
            result = run_tool(repo, name, call["function"]["arguments"])
            messages.append({"role": "tool", "tool_name": name, "content": result})
    raise AgentError(f"The model did not answer in {MAX_STEPS} steps")


def ask_local(messages: list[dict]) -> dict:
    """Send the conversation with the tools and return the next message of the model."""
    body = {
        "model": MODEL,
        "stream": False,
        "messages": messages,
        "tools": DESCRIPTIONS,
        "options": {"temperature": 0, "num_predict": MAX_TOKENS, "num_ctx": CONTEXT_TOKENS},
    }
    data = send(body, timeout=300)
    # A cut-off answer comes with status 200, only this field tells it apart.
    if data["done_reason"] == "length":
        raise AgentError(f"The answer was cut off at {MAX_TOKENS} tokens")
    return data["message"]


def ask_claude(messages: list[dict]) -> dict:
    """Do the same with Claude and return its step in the format of the local model."""
    system, *conversation = messages
    rules = system["content"] + STEP_RULES + json.dumps(DESCRIPTIONS)
    # In JSON a text from an issue cannot pretend to be another message.
    reply = claude.chat(rules, json.dumps(conversation, ensure_ascii=False), STEP_SCHEMA)
    step = json.loads(reply["text"])
    if step["tool"] == NO_TOOL:
        return {"role": "assistant", "content": step["answer"]}
    call = {"function": {"name": step["tool"], "arguments": step["arguments"]}}
    return {"role": "assistant", "content": "", "tool_calls": [call]}


MODELS = {"local": ask_local, "claude": ask_claude}


def run_tool(repo: Repository, name: str, arguments: dict) -> str:
    """Run the tool that the model asked for."""
    if name not in FUNCTIONS:
        raise AgentError(f"The model asked for an unknown tool: {name}")
    return FUNCTIONS[name](repo, **arguments)
