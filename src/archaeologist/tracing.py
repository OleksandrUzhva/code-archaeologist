"""Send the steps of an investigation to Langfuse, which shows them as a tree.

Tracing only watches: without Langfuse the investigation gives the same answer.
"""

import os
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import httpx2
from langfuse import Langfuse

# Without an address the library would send everything to the cloud of Langfuse.
DEFAULT_URL = "http://localhost:3000"
TIMEOUT = 5

# None means that nothing is sent.
client: Langfuse | None = None


def start_tracing(environment: str = "default") -> str | None:
    """Turn the tracing on if it is set up. Return a warning if the steps cannot be sent.

    The environment keeps the questions of people apart from the runs of the evaluation.
    """
    global client
    public_key = os.environ.get("LANGFUSE_PUBLIC_KEY")
    secret_key = os.environ.get("LANGFUSE_SECRET_KEY")
    if not public_key or not secret_key:
        return None
    url = os.environ.get("LANGFUSE_BASE_URL") or DEFAULT_URL
    try:
        # The library reports problems only at the end, so check the address and the keys now.
        httpx2.get(
            f"{url}/api/public/projects", auth=(public_key, secret_key), timeout=TIMEOUT
        ).raise_for_status()
    except httpx2.HTTPError as error:
        return f"Langfuse is unavailable, the steps are not sent there: {error}"
    client = Langfuse(
        public_key=public_key,
        secret_key=secret_key,
        base_url=url,
        timeout=TIMEOUT,
        environment=environment,
    )
    return None


def stop_tracing() -> None:
    """Wait until the last steps are sent, otherwise the end of the program would lose them."""
    global client
    if client:
        client.shutdown()
        client = None


@contextmanager
def trace(name: str, kind: str, **details: object) -> Iterator[Callable[..., object]]:
    """Record the work inside "with" as one step of the tree, with its time and its error.

    A step that starts inside another step becomes its branch. The result is a function that
    adds what becomes known later, such as the output.
    """
    if client is None:
        yield lambda **later: None
        return
    with client.start_as_current_observation(name=name, as_type=kind, **details) as step:
        yield step.update


def score(name: str, value: str, reason: str) -> None:
    """Attach a grade to the current tree, so that bad answers can be found by it."""
    if client:
        client.score_current_trace(name=name, value=value, data_type="CATEGORICAL", comment=reason)
