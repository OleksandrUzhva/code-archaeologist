"""Check that embeddings are calculated once and updated only when the text changes."""

from collections.abc import Iterator

import httpx2
import psycopg
import pytest

from archaeologist import embed, index


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    """Replace the model with a fake one and record the batches of texts sent to it."""
    batches = []

    def fake_embed(texts: list[str]) -> list[list[float]]:
        batches.append(texts)
        return [[len(text)] + [0] * 1023 for text in texts]

    monkeypatch.setattr(index, "embed", fake_embed)
    return batches


@pytest.fixture
def conn(migrated_database: psycopg.Connection) -> Iterator[psycopg.Connection]:
    """Add one repository with one commit and one pull request."""
    migrated_database.autocommit = True
    migrated_database.execute("INSERT INTO repositories (name) VALUES ('pallets/flask')")
    add_commit(migrated_database, "abc", "Remove cache")
    migrated_database.execute(
        "INSERT INTO pull_requests (repo_id, number, title, body, state, created_at)"
        " VALUES (1, 7, 'Faster start', 'Load later', 'open', now())"
    )
    yield migrated_database


def add_commit(connection: psycopg.Connection, sha: str, message: str) -> None:
    connection.execute(
        "INSERT INTO commits (repo_id, sha, author, authored_at, committed_at, message)"
        " VALUES (1, %s, 'Anna', now(), now(), %s)",
        [sha, message],
    )


def test_first_run_saves_embeddings_of_commits_and_pull_requests(conn, sent) -> None:
    index.index()

    assert sent == [["Remove cache"], ["Faster start\n\nLoad later"]]
    row = conn.execute("SELECT embedding, embedding_hash, embedding_model FROM commits").fetchone()
    assert row[0].startswith("[12,0,0")
    assert row[1:] == (index.get_hash("Remove cache"), "qwen3-embedding:0.6b")


def test_second_run_calculates_nothing(conn, sent, capsys) -> None:
    index.index()
    sent.clear()

    index.index()

    assert sent == []
    assert "Commits: 0 embeddings calculated, 1 up to date" in capsys.readouterr().out


def test_changed_description_is_calculated_again(conn, sent) -> None:
    index.index()
    sent.clear()
    conn.execute("UPDATE pull_requests SET body = 'The cache broke the tests'")

    index.index()

    assert sent == [["Faster start\n\nThe cache broke the tests"]]


def test_changed_state_is_not_calculated_again(conn, sent) -> None:
    index.index()
    sent.clear()
    conn.execute("UPDATE pull_requests SET state = 'closed'")

    index.index()

    assert sent == []


def test_everything_is_calculated_again_for_another_model(conn, sent, monkeypatch) -> None:
    index.index()
    sent.clear()
    monkeypatch.setattr(index, "MODEL", "better-model")

    index.index()

    assert len(sent) == 2
    assert conn.execute("SELECT embedding_model FROM commits").fetchone() == ("better-model",)


def test_pull_request_without_description_uses_the_title(conn, sent) -> None:
    conn.execute("UPDATE pull_requests SET body = NULL")

    index.index()

    assert sent[1] == ["Faster start"]


def test_long_text_is_cut_and_empty_text_is_skipped(conn, sent) -> None:
    conn.execute("UPDATE commits SET message = repeat('a', 9000)")
    add_commit(conn, "def", " ")

    index.index()

    assert sent[0] == ["a" * 8000]


def test_finished_batches_are_kept_after_a_failure(conn, sent, monkeypatch) -> None:
    monkeypatch.setattr(index, "BATCH_SIZE", 1)
    add_commit(conn, "def", "Second")
    fake_embed = index.embed

    def fail_on_second(texts: list[str]) -> list[list[float]]:
        if texts == ["Second"]:
            raise httpx2.ConnectError("refused")
        return fake_embed(texts)

    monkeypatch.setattr(index, "embed", fail_on_second)

    with pytest.raises(httpx2.ConnectError):
        index.index()

    rows = conn.execute("SELECT sha, embedding IS NULL FROM commits ORDER BY sha").fetchall()
    assert rows == [("abc", False), ("def", True)]


def test_embed_sends_all_texts_in_one_request(monkeypatch) -> None:
    requests = []

    def post(url, json, timeout):
        requests.append((url, json))
        reply = {"embeddings": [[0.1], [0.2]]}
        return httpx2.Response(200, json=reply, request=httpx2.Request("POST", url))

    monkeypatch.setattr(httpx2, "post", post)

    assert embed.embed(["one", "two"]) == [[0.1], [0.2]]
    assert requests == [
        (
            "http://localhost:11434/api/embed",
            {"model": "qwen3-embedding:0.6b", "input": ["one", "two"]},
        )
    ]


def test_code_gets_embeddings(conn, sent) -> None:
    conn.execute(
        "INSERT INTO code_chunks (repo_id, path, signature, start_line, end_line, content)"
        " VALUES (1, 'app.py', 'f()', 1, 1, 'x = 1')"
    )

    index.index()

    assert sent[-1] == ["app.py\nf()\nx = 1"]
    assert conn.execute("SELECT embedding_model FROM code_chunks").fetchone() == (index.MODEL,)
