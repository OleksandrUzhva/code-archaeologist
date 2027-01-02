"""Hide passwords and keys in everything that is written to logs and traces."""

import os
import re

HIDDEN = "***"
# A shorter value, such as "test", can be a usual word.
MIN_CHARS = 8

SECRET_NAME = re.compile(r"(PASSWORD|TOKEN|SECRET|KEY)$")
# A key of a stranger is not in our settings, but the common services give keys a known beginning.
KEY_SHAPES = re.compile(
    r"\bgithub_pat_\w{20,}"
    r"|\bgh[pousr]_[A-Za-z0-9]{30,}"
    r"|\bsk[-_](?=[\w-]*\d)[\w-]{16,}"  # Anthropic, OpenAI, Stripe, Langfuse
    r"|\bAKIA[0-9A-Z]{16}\b"  # Amazon
    r"|\bAIza[\w-]{35}"  # Google
    r"|\bxox[abprs]-[\w-]{10,}"  # Slack
    r"|-----BEGIN [A-Z ]*PRIVATE KEY-----.*?(?:-----END [A-Z ]*PRIVATE KEY-----|\Z)",
    re.DOTALL,
)


def is_secret_name(name: str) -> bool:
    """Tell by the name of an environment variable whether its value must stay hidden."""
    return bool(SECRET_NAME.search(name.upper()))


def redact(data: object) -> object:
    """Return a copy without the secrets, also inside lists and dictionaries."""
    if isinstance(data, str):
        return redact_text(data)
    if isinstance(data, dict):
        return {key: redact(value) for key, value in data.items()}
    if isinstance(data, list | tuple):
        return [redact(value) for value in data]
    return data


def redact_text(text: str) -> str:
    values = {value for name, value in os.environ.items() if is_secret_name(name)}
    # The longest first: one value can be a part of another.
    for value in sorted(values, key=len, reverse=True):
        if len(value) >= MIN_CHARS:
            text = text.replace(value, HIDDEN)
    return KEY_SHAPES.sub(HIDDEN, text)
