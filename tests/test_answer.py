from datetime import datetime

import pytest

from archaeologist import answer
from archaeologist.answer import build_prompt
from archaeologist.search import Result


def make_result(text: str) -> Result:
    return Result("commit", "pallets/flask", "abc", datetime(2020, 5, 1), text, 0.2)


def test_prompt_has_numbered_records_with_dates_and_the_question():
    prompt = build_prompt("Why?", [make_result("Move to GitHub Actions"), make_result("Fix")])

    assert prompt == (
        "Record 1 (2020-05-01): Move to GitHub Actions\nRecord 2 (2020-05-01): Fix\nQuestion: Why?"
    )


def test_model_gets_the_five_closest_records(monkeypatch):
    sent = []

    def fake_chat(system, user, schema):
        sent.append(user)
        return {"text": '{"answer": "Because it was slow"}'}

    found = [make_result(f"Commit {number}") for number in range(1, 11)]
    monkeypatch.setattr(answer, "search", lambda question: found)
    monkeypatch.setattr(answer, "chat", fake_chat)

    text, used = answer.answer_question("Why?")

    assert text == "Because it was slow"
    assert used == found[:5]
    assert "Record 5 (2020-05-01): Commit 5" in sent[0]
    assert "Commit 6" not in sent[0]


def test_long_record_is_cut(monkeypatch):
    sent = []
    monkeypatch.setattr(
        answer, "chat", lambda system, user, schema: sent.append(user) or {"text": '{"answer": ""}'}
    )

    answer.answer_from("Why?", [make_result("x" * 5000)])

    assert sent[0].count("x") == 1500


def test_model_is_not_asked_without_records(monkeypatch):
    monkeypatch.setattr(answer, "search", lambda question: [])
    monkeypatch.setattr(answer, "chat", lambda *args, **kwargs: pytest.fail("the model was asked"))

    assert answer.answer_question("Why?") == ("", [])
