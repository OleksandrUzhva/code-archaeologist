"""Ask Claude through the claude command, which uses the subscription of the signed-in user."""

import json
import os
import subprocess
import tempfile
import time
from threading import Timer

from archaeologist.redact import is_secret_name

MODEL = "sonnet"
TIMEOUT = 180

# Claude can keep the text it has read and take less money for the same beginning next time.
# Writing to this cache costs more than reading as usual, so a text that is read once must not
# get there. The steps of a conversation follow in seconds, so the cheapest cache is enough.
NO_CACHE = {"DISABLE_PROMPT_CACHING": "1"}
SHORT_CACHE = {"FORCE_PROMPT_CACHING_5M": "1"}


class ClaudeError(Exception):
    """Claude did not answer: it is not installed, not signed in, or the limit is used up."""


def chat(system: str, user: str, schema: dict, model: str = MODEL) -> dict:
    """Send a system rule and a user message, return the text with the number of tokens used."""
    command = [*build_command(system, schema, model), "--output-format", "json"]
    try:
        result = subprocess.run(
            command,
            input=user,
            capture_output=True,
            encoding="utf-8",
            timeout=TIMEOUT,
            env=build_env(NO_CACHE),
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
    return read_reply(data)


class Conversation:
    """Several messages to one running claude command, which remembers the earlier ones.

    Only the new message is paid for in full, the beginning is read from the cache.
    Close it at the end, also after an error: otherwise the command would keep running.
    """

    def __init__(self, system: str, schema: dict) -> None:
        command = [
            *build_command(system, schema, MODEL),
            *("--input-format", "stream-json"),
            *("--output-format", "stream-json"),
            "--verbose",
        ]
        self.paid = 0.0
        # A file cannot fill up and block the command, as a pipe that nobody reads would.
        self.errors = tempfile.TemporaryFile("w+", encoding="utf-8")
        try:
            self.process = subprocess.Popen(
                command,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self.errors,
                encoding="utf-8",
                env=build_env(SHORT_CACHE),
                cwd=tempfile.gettempdir(),
            )
        except FileNotFoundError as error:
            self.errors.close()
            raise ClaudeError("the claude command is not installed") from error

    def close(self) -> None:
        # Nothing is saved, so there is nothing to wait for.
        self.process.kill()
        self.process.communicate()
        self.errors.close()

    def send(self, text: str) -> dict:
        """Send the next message, return the reply in the same format as chat."""
        message = {"type": "user", "message": {"role": "user", "content": text}}
        started = time.monotonic()
        # Reading has no time limit of its own, but it ends when the command is stopped.
        timer = Timer(TIMEOUT, self.process.kill)
        timer.start()
        try:
            self.process.stdin.write(json.dumps(message) + "\n")
            self.process.stdin.flush()
            data = self.read_result()
        except BrokenPipeError:
            data = None
        finally:
            timer.cancel()
        if data is None:
            if time.monotonic() - started >= TIMEOUT:
                raise ClaudeError(f"no answer in {TIMEOUT} seconds")
            self.errors.seek(0)
            raise ClaudeError(self.errors.read().strip() or "the claude command has stopped")
        reply = read_reply(data)
        # The command reports the price of the whole conversation so far.
        total, reply["price"] = reply["price"], reply["price"] - self.paid
        self.paid = total
        return reply

    def read_result(self) -> dict | None:
        """Skip the messages about the progress. None means that the command has ended."""
        for line in self.process.stdout:
            data = json.loads(line)
            if data["type"] == "result":
                return data
        return None


def build_command(system: str, schema: dict, model: str) -> list[str]:
    return [
        "claude",
        "--print",
        *("--model", model),
        *("--system-prompt", system),
        *("--json-schema", json.dumps(schema)),
        # The sources are written by strangers, so Claude gets no tools and can only answer.
        *("--tools", ""),
        # Personal settings and instructions must not change the answer.
        "--safe-mode",
        "--no-session-persistence",
    ]


def build_env(cache: dict[str, str]) -> dict[str, str]:
    # With this key every request would be paid for separately instead of using the subscription.
    # Our other secrets are not its business either. Its own settings stay.
    return {
        name: value
        for name, value in os.environ.items()
        if name.startswith("CLAUDE") or not is_secret_name(name)
    } | cache


def read_reply(data: dict) -> dict:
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
