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
        usage = {"input": reply["input_tokens"], "output": reply["output_tokens"]}
        note(output=reply["text"], usage_details=usage)
    return reply
