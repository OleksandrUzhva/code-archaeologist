import json
import subprocess

import httpx2
import pytest
from pydantic import ValidationError

from archaeologist import summarize
from archaeologist.summary import CommitSummary

ANSWER = {
    "change_type": "fix",
    "what_changed": "Login rejects an empty password",
    "reason": None,
    "confidence": "low",
}


def fake_chat(answer: dict, sent: list):
    """Build a replacement for chat that records the request and returns a fixed answer."""

    def chat(system, user, schema=None):
        sent.append({"system": system, "user": user, "schema": schema})
        return {"text": json.dumps(answer), "input_tokens": 10, "output_tokens": 20}

    return chat


def test_summarize_sends_prompt_and_schema_and_returns_summary(monkeypatch, tmp_path):
    sent = []
    prompt_file = tmp_path / "prompt.md"
    prompt_file.write_text("Describe the commit.\n", encoding="utf-8")
    monkeypatch.setattr(summarize, "PROMPT_FILE", prompt_file)
    monkeypatch.setattr(summarize, "chat", fake_chat(ANSWER, sent))

    summary, answer = summarize.summarize("the diff")

    assert summary == CommitSummary(**ANSWER)
    assert answer["input_tokens"] == 10
    assert sent == [
        {
            "system": "Describe the commit.",
            "user": "the diff",
            "schema": CommitSummary.model_json_schema(),
        }
    ]


def test_prompt_describes_every_field_of_the_summary():
    prompt = summarize.PROMPT_FILE.read_text(encoding="utf-8")

    for field in CommitSummary.model_fields:
        assert f"{field}:" in prompt


def test_summarize_rejects_answer_that_breaks_the_format(monkeypatch):
    monkeypatch.setattr(summarize, "chat", fake_chat(ANSWER | {"change_type": "docs"}, []))

    with pytest.raises(ValidationError):
        summarize.summarize("the diff")


def test_summarize_rejects_long_commit_without_calling_the_model(monkeypatch):
    sent = []
    monkeypatch.setattr(summarize, "chat", fake_chat(ANSWER, sent))

    with pytest.raises(ValueError, match="too long"):
        summarize.summarize("x" * (summarize.MAX_COMMIT_CHARS + 1))
    assert sent == []


def test_read_commit_returns_message_and_diff(tmp_path):
    def git(*args):
        identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com"]
        subprocess.run(["git", "-C", tmp_path, *identity, *args], check=True, capture_output=True)

    git("init")
    (tmp_path / "login.py").write_text("print('hi')\n")
    git("add", "login.py")
    git("commit", "--no-gpg-sign", "-m", "Add login")

    commit = summarize.read_commit(str(tmp_path), "HEAD")

    assert commit.startswith("Message:\nAdd login")
    assert "+print('hi')" in commit


def test_read_commit_explains_unknown_commit(tmp_path):
    subprocess.run(["git", "-C", tmp_path, "init"], check=True, capture_output=True)

    with pytest.raises(ValueError, match="Git cannot read the commit"):
        summarize.read_commit(str(tmp_path), "abc123")


def test_bad_commit_is_skipped_and_the_rest_is_processed(monkeypatch, capsys):
    texts = {"good1": "Message:\nOne", "long": "x" * 10_000, "good2": "Message:\nTwo"}
    monkeypatch.setattr(summarize, "read_commit", lambda repo, sha: texts[sha])
    monkeypatch.setattr(summarize, "chat", fake_chat(ANSWER, []))

    assert summarize.summarize_all("repo", ["good1", "long", "good2"]) == ["long"]

    output = capsys.readouterr().out
    assert "=== good1: One" in output
    assert "=== long: SKIPPED\nThe commit is too long" in output
    assert "=== good2: Two" in output
    assert "tokens:     10 in, 20 out" in output
    assert "about $0.00001" in output


def test_unavailable_model_stops_the_run(monkeypatch):
    def chat(system, user, schema=None):
        raise httpx2.ConnectError("refused")

    monkeypatch.setattr(summarize, "read_commit", lambda repo, sha: "Message:\nOne")
    monkeypatch.setattr(summarize, "chat", chat)

    with pytest.raises(httpx2.ConnectError):
        summarize.summarize_all("repo", ["one", "two"])
