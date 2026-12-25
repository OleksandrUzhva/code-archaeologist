"""Check what the model gets and how its reply is used. The real model is never called."""

import json

import pytest

from archaeologist import faithfulness
from archaeologist.answer import Statement
from archaeologist.context import Source


def make_statement(text: str, label: str) -> Statement:
    source = Source(label, "Title", "https://example.com", f"[{label}] text")
    return Statement(text, "quote", source, True)


STATEMENTS = [
    make_statement("One", "PR 7"),
    make_statement("Two", "issue 5"),
    make_statement("Three", "PR 7"),
]


def fake_chat(monkeypatch, *supported: bool) -> list:
    sent = []

    def chat(system, user, schema, model):
        sent.append(user)
        return {
            "text": json.dumps({"checks": [{"reason": "r", "supported": s} for s in supported]})
        }

    monkeypatch.setattr(faithfulness, "chat", chat)
    return sent


def test_every_source_is_sent_once_and_statements_name_theirs():
    assert faithfulness.build_prompt(STATEMENTS) == (
        "[PR 7] text\n\n[issue 5] text\n\n"
        "Statements:\n1. [PR 7] One\n2. [issue 5] Two\n3. [PR 7] Three"
    )


def test_checks_keep_the_order_of_the_statements(monkeypatch):
    fake_chat(monkeypatch, True, False, True)

    checks = faithfulness.check_statements(STATEMENTS)

    assert [check.supported for check in checks] == [True, False, True]


def test_missing_check_is_an_error(monkeypatch):
    fake_chat(monkeypatch, True, True)

    with pytest.raises(ValueError, match="checked 2 statements of 3"):
        faithfulness.check_statements(STATEMENTS)


def test_empty_answer_does_not_need_the_model(monkeypatch):
    sent = fake_chat(monkeypatch)

    assert faithfulness.check_statements([]) == []
    assert sent == []
