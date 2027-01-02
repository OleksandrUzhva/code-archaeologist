"""Check when a saved reply is used. The real model is never called."""

import json

import pytest

from archaeologist import answer, saved
from archaeologist.context import Source
from archaeologist.saved import Saving, get_reply


class FakeModel:
    """Counts the requests and gives every reply its number."""

    def __init__(self):
        self.calls = 0

    def chat(self, system, user, schema, model):
        self.calls += 1
        return {"text": f"reply {self.calls}"}


REQUEST = {"system": "Rules", "user": "Why?", "schema": {"type": "object"}, "model": "claude"}


def ask(fake: FakeModel, saving: Saving | None, **changes) -> str:
    text, _ = get_reply(saving, fake.chat, str, **(REQUEST | changes))
    return text


def test_same_request_is_sent_once(migrated_database):
    model = FakeModel()

    first = get_reply(Saving(), model.chat, str, **REQUEST)
    text, saved_at = get_reply(Saving(), model.chat, str, **REQUEST)

    assert first == ("reply 1", None)
    assert text == "reply 1"
    assert saved_at is not None
    assert model.calls == 1


@pytest.mark.parametrize(
    "change",
    [
        {"system": "Other rules"},
        {"user": "[PR 10] merged\nWhy?"},
        {"schema": {"type": "array"}},
        {"model": "local"},
    ],
)
def test_any_change_of_the_request_goes_to_the_model(migrated_database, change):
    model = FakeModel()
    ask(model, Saving())

    assert ask(model, Saving(), **change) == "reply 2"


def test_fresh_reply_replaces_the_saved_one(migrated_database):
    model = FakeModel()
    ask(model, Saving())

    assert ask(model, Saving(fresh=True)) == "reply 2"
    assert ask(model, Saving()) == "reply 2"


def test_nothing_is_saved_unless_it_is_turned_on(monkeypatch):
    monkeypatch.setattr(saved.db, "connect", lambda: pytest.fail("the database was used"))
    model = FakeModel()

    assert [ask(model, None), ask(model, None)] == ["reply 1", "reply 2"]


def test_unusable_reply_is_not_saved(migrated_database):
    model = FakeModel()

    with pytest.raises(ValueError):
        get_reply(Saving(), model.chat, int, **REQUEST)

    assert ask(model, Saving()) == "reply 2"


def test_answer_is_written_again_when_a_source_changes(migrated_database, monkeypatch):
    """The state of a pull request is a part of its text, the question stays the same."""
    state = "opened 2026-05-01, not merged yet"
    sent = []

    def collect(question, queries, repo):
        return [Source("PR 10", "Dark theme", "https://example.com", f"[PR 10] {state}")]

    def chat(system, user, schema, model):
        sent.append(user)
        claim = {"source": "PR 10", "quote": state, "text": f"PR 10 is {state}"}
        return {"text": json.dumps({"claims": [claim], "answered": True})}

    monkeypatch.setattr(answer, "rewrite", lambda question, model, repo, saving: ["dark theme"])
    monkeypatch.setattr(answer, "collect", collect)
    monkeypatch.setattr(answer, "chat", chat)

    def get_text() -> str:
        return answer.answer_question("Is there a theme?", saving=Saving()).statements[0].text

    assert get_text() == get_text() == "PR 10 is opened 2026-05-01, not merged yet"
    assert len(sent) == 1
    state = "merged 2026-05-02"
    assert get_text() == "PR 10 is merged 2026-05-02"
    assert len(sent) == 2
