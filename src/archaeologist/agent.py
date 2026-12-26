"""Investigate a question step by step: the model asks for tools, this code runs them."""

from archaeologist.ask import MAX_TOKENS, MODEL, send
from archaeologist.git_history import run_git, to_text

SYSTEM = (
    "You investigate the history of a code repository. "
    "Use the tools to find facts, do not guess. "
    "Answer briefly, in the language of the question."
)

# How many times the model may reply. Without a limit it could ask for tools forever.
MAX_STEPS = 5

# The model sees only this description, not the code of the function.
GET_BLAME = {
    "type": "function",
    "function": {
        "name": "get_blame",
        "description": "Returns the last commit that changed a line of a file, "
        "its author and date. Use it when the question is why a line is written this way, "
        "or who changed it, when and in which commit.",
        "parameters": {
            "type": "object",
            "properties": {
                "file": {
                    "type": "string",
                    "description": "Path from the root of the repository, such as src/flask/app.py",
                },
                "line": {"type": "integer", "description": "Number of the line, such as 42"},
            },
            "required": ["file", "line"],
        },
    },
}


class AgentError(Exception):
    """The agent stopped without an answer."""


def investigate(question: str, repo: str) -> str:
    """Repeat "the model asks, the tool runs" until the model answers the question."""
    messages = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": question},
    ]
    for _ in range(MAX_STEPS):
        # The model remembers nothing, so every request has the whole conversation.
        reply = ask_model(messages)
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


def ask_model(messages: list[dict]) -> dict:
    """Send the conversation with the tools and return the next message of the model."""
    body = {
        "model": MODEL,
        "stream": False,
        "messages": messages,
        "tools": [GET_BLAME],
        "options": {"temperature": 0, "num_predict": MAX_TOKENS},
    }
    data = send(body, timeout=300)
    # A cut-off answer comes with status 200, only this field tells it apart.
    if data["done_reason"] == "length":
        raise AgentError(f"The answer was cut off at {MAX_TOKENS} tokens")
    return data["message"]


def run_tool(repo: str, name: str, arguments: dict) -> str:
    """Run the tool that the model asked for."""
    if name != "get_blame":
        raise AgentError(f"The model asked for an unknown tool: {name}")
    return get_blame(repo, arguments["file"], arguments["line"])


def get_blame(repo: str, file: str, line: int) -> str:
    """Return the last commit that changed this line, its author and date."""
    blame = run_git(repo, ["blame", "--porcelain", "-L", f"{line},{line}", "HEAD", "--", file])
    sha = to_text(blame).split()[0]
    commit = run_git(
        repo, ["log", "-1", "--no-show-signature", "--format=commit %h, author %an, date %as", sha]
    )
    return to_text(commit).strip()
