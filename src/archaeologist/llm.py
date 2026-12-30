"""One place that chooses which model answers."""

from archaeologist import ask, claude
from archaeologist.tracing import trace

# local is free and works offline, claude is stronger and uses the limits of a subscription.
MODELS = {"local": ask.chat, "claude": claude.chat}
MODEL_NAMES = {"local": ask.MODEL, "claude": claude.MODEL}
DEFAULT_MODEL = "claude"


def chat(system: str, user: str, schema: dict, model: str) -> dict:
    """Send the same request to the chosen model, the result has the same format for all."""
    messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    with trace("model", "generation", input=messages, model=MODEL_NAMES[model]) as note:
        reply = MODELS[model](system, user, schema)
        note(output=reply["text"], **describe_usage(**reply))
    return reply


def describe_usage(
    input_tokens: int,
    output_tokens: int,
    written_tokens: int = 0,
    cached_tokens: int = 0,
    price: float | None = None,
    **other: object,
) -> dict:
    """Describe the tokens and the price of a request in the format of Langfuse.

    It adds up all the names with "input", so the parts must not overlap.
    """
    usage = {
        "input": input_tokens - written_tokens - cached_tokens,
        "cache_creation_input_tokens": written_tokens,
        "cache_read_input_tokens": cached_tokens,
        "output": output_tokens,
    }
    details = {"usage_details": {name: count for name, count in usage.items() if count}}
    if price is not None:
        details["cost_details"] = {"total": price}
    return details
