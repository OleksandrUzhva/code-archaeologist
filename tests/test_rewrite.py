"""Check what the model gets to rewrite a question. The real model is never called."""

import psycopg
import pytest
from pydantic import ValidationError

from archaeologist import rewrite


def fake_chat(monkeypatch, text: str) -> list:
    sent = []

    def chat(system, user, schema, model):
        sent.append((user, model))
        return {"text": text}

    monkeypatch.setattr(rewrite, "chat", chat)
    return sent


def test_model_knows_the_repository(migrated_database: psycopg.Connection, monkeypatch) -> None:
    migrated_database.autocommit = True
    migrated_database.execute("INSERT INTO repositories (name) VALUES ('pallets/flask')")
    sent = fake_chat(monkeypatch, '{"queries": ["nested blueprints", "Blueprint.register"]}')

    assert rewrite.rewrite("Почему?", "local") == ["nested blueprints", "Blueprint.register"]
    assert sent == [("Repository: pallets/flask\nQuestion: Почему?", "local")]


def test_answer_without_queries_is_an_error(migrated_database, monkeypatch) -> None:
    fake_chat(monkeypatch, '{"queries": []}')

    with pytest.raises(ValidationError):
        rewrite.rewrite("Why?")


def test_only_the_chosen_repository_is_named(monkeypatch) -> None:
    sent = fake_chat(monkeypatch, '{"queries": ["rerun order"]}')

    rewrite.rewrite("Why?", "local", "pytest-dev/pytest-rerunfailures")

    assert sent == [("Repository: pytest-dev/pytest-rerunfailures\nQuestion: Why?", "local")]
