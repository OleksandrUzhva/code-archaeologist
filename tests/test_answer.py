import json

import pytest

from archaeologist import answer
from archaeologist.context import Source


def make_source(label: str, text: str) -> Source:
    return Source(label, "Title", "https://example.com", text)


SOURCES = [
    make_source("PR 7", "[PR 7] merged 2020-06-02\nRemove the cache"),
    make_source("issue 5", "[issue 5] The cache\nreturned `old` pages"),
]


def reply(monkeypatch, answered: bool = True, **claim: str) -> list:
    """Replace the model with a fake one that returns this claim, return what was sent to it."""
    sent = []

    def fake_chat(system, user, schema, model):
        sent.append((schema, model))
        return {"text": json.dumps({"claims": [claim], "answered": answered})}

    monkeypatch.setattr(answer, "chat", fake_chat)
    return sent


def test_prompt_has_the_sources_and_then_the_question():
    prompt = answer.build_prompt("Why?", [make_source("a", "[a] One"), make_source("b", "[b] Two")])

    assert prompt == "[a] One\n\n[b] Two\n\nQuestion: Why?"


def test_statement_leads_to_its_source(monkeypatch):
    monkeypatch.setattr(answer, "rewrite", lambda question, model, repo, saving: ["query"])
    monkeypatch.setattr(
        answer, "collect", lambda question, queries, repo: SOURCES if queries == ["query"] else []
    )
    reply(monkeypatch, source="issue 5", quote="cache returned `old` pages", text="Старые страницы")

    result = answer.answer_question("Почему?")

    [statement] = result.statements
    assert (statement.text, statement.source) == ("Старые страницы", SOURCES[1])
    assert statement.quote_found
    assert result.sources == SOURCES


def test_model_can_choose_only_the_given_sources(monkeypatch):
    sent = reply(monkeypatch, source="PR 7", quote="Remove the cache", text="x")

    answer.answer_from("Why?", SOURCES, "claude")

    [(schema, model)] = sent
    assert model == "claude"
    assert schema["$defs"]["Claim"]["properties"]["source"]["enum"] == ["PR 7", "issue 5"]


def test_unknown_source_is_an_error(monkeypatch):
    reply(monkeypatch, source="PR 999", quote="Remove the cache", text="x")

    with pytest.raises(ValueError, match="unknown source: PR 999"):
        answer.answer_from("Why?", SOURCES)


@pytest.mark.parametrize(
    "quote, found",
    [
        ("Remove the cache", True),
        ("  remove   THE\ncache. ", True),
        ("merged 2020-06-02", True),
        ("Remove the slow cache", False),
        ("cache", False),  # too short to prove anything
        ("", False),
    ],
)
def test_quote_is_checked(monkeypatch, quote, found):
    reply(monkeypatch, source="PR 7", quote=quote, text="x")

    [statement] = answer.answer_from("Why?", SOURCES)

    assert statement.quote_found == found


def test_model_can_say_that_there_is_no_answer(monkeypatch):
    reply(monkeypatch, answered=False, source="PR 7", quote="Remove the cache", text="A guess")

    assert answer.answer_from("Why?", SOURCES) == []


def test_model_is_not_asked_without_sources(monkeypatch):
    monkeypatch.setattr(answer, "rewrite", lambda question, model, repo, saving: ["query"])
    monkeypatch.setattr(answer, "collect", lambda question, queries, repo: [])
    monkeypatch.setattr(answer, "chat", lambda *args, **kwargs: pytest.fail("the model was asked"))

    assert answer.answer_question("Why?") == answer.Reply([], [])
