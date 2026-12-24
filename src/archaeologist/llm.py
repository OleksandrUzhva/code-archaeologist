"""One place that chooses which model answers."""

from archaeologist import ask, claude

# local is free and works offline, claude is stronger and uses the limits of a subscription.
MODELS = {"local": ask.chat, "claude": claude.chat}
DEFAULT_MODEL = "claude"


def chat(system: str, user: str, schema: dict, model: str) -> dict:
    """Send the same request to the chosen model, the result has the same format for all."""
    return MODELS[model](system, user, schema)
