"""Ask Claude through the claude command, which uses the subscription of the signed-in user."""

import json
import os
import subprocess
import tempfile

MODEL = "sonnet"
TIMEOUT = 180


class ClaudeError(Exception):
    """Claude did not answer: it is not installed, not signed in, or the limit is used up."""


def chat(system: str, user: str, schema: dict) -> dict:
    """Send a system rule and a user message, return the text with the number of tokens used."""
    command = [
        "claude",
        "--print",
        *("--model", MODEL),
        *("--system-prompt", system),
        *("--json-schema", json.dumps(schema)),
        *("--output-format", "json"),
        # The sources are written by strangers, so Claude gets no tools and can only answer.
        *("--tools", ""),
        # Personal settings and instructions must not change the answer.
        "--safe-mode",
        "--no-session-persistence",
    ]
    # With this key every request would be paid for separately instead of using the subscription.
    env = {name: value for name, value in os.environ.items() if name != "ANTHROPIC_API_KEY"}
    try:
        result = subprocess.run(
            command,
            input=user,
            capture_output=True,
            encoding="utf-8",
            timeout=TIMEOUT,
            env=env,
            cwd=tempfile.gettempdir(),
        )
    except FileNotFoundError as error:
        raise ClaudeError("the claude command is not installed") from error
    except subprocess.TimeoutExpired as error:
        raise ClaudeError(f"no answer in {TIMEOUT} seconds") from error
    try:
        data = json.loads(result.stdout)
    except ValueError as error:
        raise ClaudeError(result.stderr.strip() or "the output is not readable") from error
    if data["is_error"] or "structured_output" not in data:
        raise ClaudeError(data.get("result") or data.get("subtype", "unknown error"))
    usage = data["usage"]
    written, cached = usage["cache_creation_input_tokens"], usage["cache_read_input_tokens"]
    return {
        "text": json.dumps(data["structured_output"]),
        "input_tokens": usage["input_tokens"] + written + cached,
        "output_tokens": usage["output_tokens"],
        # Parts of the input: writing to the cache costs more than usual, reading much less.
        "written_tokens": written,
        "cached_tokens": cached,
        # Dollars for the same request in the paid API, the subscription does not charge them.
        "price": data["total_cost_usd"],
    }
