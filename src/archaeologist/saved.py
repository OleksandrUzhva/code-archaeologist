"""Keep the replies of the model, so that the same request is paid only once."""

import json
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime
from hashlib import sha256

from archaeologist import db
from archaeologist.llm import MODEL_NAMES
from archaeologist.tracing import trace

SAVE = """
    INSERT INTO saved_replies (request_hash, reply) VALUES (%s, %s)
    ON CONFLICT (request_hash) DO UPDATE SET reply = EXCLUDED.reply, created_at = now()
"""


@dataclass
class Saving:
    """Turns on the saved replies. Without it every request goes to the model."""

    # Ask the model again and replace what was saved.
    fresh: bool = False


def get_reply[T](
    saving: Saving | None,
    chat: Callable[..., dict],
    parse: Callable[[str], T],
    system: str,
    user: str,
    schema: dict,
    model: str,
) -> tuple[T, datetime | None]:
    """Return the parsed reply and when it was saved, or None if the model has just written it."""
    if saving is None:
        return parse(chat(system, user, schema, model)["text"]), None
    key = make_key(system, user, schema, model)
    found = None if saving.fresh else find(key)
    if found:
        text, saved_at = found
        with trace("saved reply", "span", metadata={"saved_at": str(saved_at)}) as note:
            note(output=text)
        return parse(text), saved_at
    text = chat(system, user, schema, model)["text"]
    # A reply that cannot be used raises an error here and is not saved.
    result = parse(text)
    with db.connect() as conn:
        conn.execute(SAVE, [key, text])
    return result, None


def make_key(system: str, user: str, schema: dict, model: str) -> str:
    """Hash everything the model gets. A change in any of it gives another key.

    The records that were found are a part of the request, so an old reply is not used
    after they change.
    """
    request = json.dumps([MODEL_NAMES[model], system, user, schema], sort_keys=True)
    return sha256(request.encode()).hexdigest()


def find(key: str) -> tuple[str, datetime] | None:
    with db.connect() as conn:
        return conn.execute(
            "SELECT reply, created_at FROM saved_replies WHERE request_hash = %s", [key]
        ).fetchone()
