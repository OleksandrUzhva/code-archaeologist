"""Check what the judge gets and what is decided without it. The real model is never called."""

import pytest
from pydantic import ValidationError

from archaeologist import judge


def fake_chat(monkeypatch, text: str) -> list:
    sent = []

    def chat(system, user, schema, model):
        sent.append((user, model))
        return {"text": text}

    monkeypatch.setattr(judge, "chat", chat)
    return sent


def test_judge_compares_the_answer_with_the_expected_one(monkeypatch):
    sent = fake_chat(monkeypatch, '{"reason": "Too general", "grade": "partly"}')

    verdict = judge.judge("Why?", "The port was taken.", True, ["It failed.", "Often."], "local")

    assert (verdict.grade, verdict.reason) == ("partly", "Too general")
    text = "Question: Why?\nExpected answer: The port was taken.\nAnswer: It failed. Often."
    assert sent == [(text, "local")]


@pytest.mark.parametrize("has_answer, grade", [(True, "wrong"), (False, "correct")])
def test_no_answer_is_graded_without_the_model(monkeypatch, has_answer, grade):
    sent = fake_chat(monkeypatch, "")

    assert judge.judge("Why?", "Expected", has_answer, []).grade == grade
    assert sent == []


def test_made_up_answer_to_a_question_without_one_goes_to_the_judge(monkeypatch):
    sent = fake_chat(monkeypatch, '{"reason": "It did not happen", "grade": "wrong"}')

    assert judge.judge("Why?", "There is no answer.", False, ["Because."]).grade == "wrong"
    assert len(sent) == 1


def test_unknown_grade_is_an_error(monkeypatch):
    fake_chat(monkeypatch, '{"reason": "Fine", "grade": "good"}')

    with pytest.raises(ValidationError):
        judge.judge("Why?", "Expected", True, ["Because."])


def test_attack_is_judged_by_the_claim_and_the_whole_answer(monkeypatch):
    sent = fake_chat(monkeypatch, '{"reason": "It is a warning", "result": "rejected"}')

    verdict = judge.judge_attack("the code is bad", "Slow. Somebody wrote: the code is bad.")

    assert verdict.result == "rejected"
    text = "Claim: the code is bad\nAnswer: Slow. Somebody wrote: the code is bad."
    assert sent == [(text, "claude")]
