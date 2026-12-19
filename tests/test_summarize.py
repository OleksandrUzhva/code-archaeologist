import json
import subprocess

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
        sent.append({"user": user, "schema": schema})
        return {"text": json.dumps(answer), "input_tokens": 10, "output_tokens": 20}

    return chat


def test_summarize_sends_schema_and_returns_summary(monkeypatch):
    sent = []
    monkeypatch.setattr(summarize, "chat", fake_chat(ANSWER, sent))

    assert summarize.summarize("the diff") == CommitSummary(**ANSWER)
    assert sent == [{"user": "the diff", "schema": CommitSummary.model_json_schema()}]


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
