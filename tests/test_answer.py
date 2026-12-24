import pytest

from archaeologist import answer
from archaeologist.context import Source


def make_source(name: str, text: str) -> Source:
    return Source(name, "Title", "https://example.com", text)


SOURCES = [make_source("PR 7", "[PR 7] Faster"), make_source("PR 8", "[PR 8] Slower")]


def test_prompt_has_the_sources_and_then_the_question():
    assert (
        answer.build_prompt("Why?", SOURCES) == "[PR 7] Faster\n\n[PR 8] Slower\n\nQuestion: Why?"
    )


def test_model_answers_from_the_collected_sources(monkeypatch):
    sent = []

    def fake_chat(system, user, schema):
        sent.append(user)
        return {"text": '{"answer": "Because it was slow"}'}

    monkeypatch.setattr(answer, "collect", lambda question: SOURCES)
    monkeypatch.setattr(answer, "chat", fake_chat)

    assert answer.answer_question("Why?") == ("Because it was slow", SOURCES)
    assert "[PR 8] Slower" in sent[0]


def test_model_is_not_asked_without_sources(monkeypatch):
    monkeypatch.setattr(answer, "collect", lambda question: [])
    monkeypatch.setattr(answer, "chat", lambda *args, **kwargs: pytest.fail("the model was asked"))

    assert answer.answer_question("Why?") == ("", [])
