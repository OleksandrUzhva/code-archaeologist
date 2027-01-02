"""Check which texts are collected for the model and how they are described."""

from collections.abc import Iterator
from datetime import UTC, datetime

import psycopg
import pytest

from archaeologist import context
from archaeologist.context import Source, fit
from archaeologist.search import CodeResult, Result

NAME = "pallets/flask"


@pytest.fixture
def conn(migrated_database: psycopg.Connection) -> Iterator[psycopg.Connection]:
    """Add PR 7 with commit "abc", which closes issue 5, a rejected PR 8 and an open PR 9."""
    migrated_database.autocommit = True
    migrated_database.execute("INSERT INTO repositories (name) VALUES (%s)", [NAME])
    migrated_database.execute(
        "INSERT INTO pull_requests (repo_id, number, title, state, created_at, merged_at) VALUES"
        " (1, 7, 'x', 'closed', '2020-05-01', '2020-06-02'), (1, 8, 'x', 'closed', now(), NULL),"
        " (1, 9, 'x', 'open', now(), NULL)"
    )
    migrated_database.execute(
        "INSERT INTO issues (repo_id, number, title, body, state, created_at)"
        " VALUES (1, 5, 'Slow start', 'It takes a minute', 'closed', now())"
    )
    migrated_database.execute(
        "INSERT INTO links (repo_id, source_kind, source_id, kind, target_number) VALUES"
        " (1, 'commit', 'abc', 'part_of', 7), (1, 'commit', 'abc', 'closes', 5),"
        " (1, 'pull_request', '7', 'closes', 5), (1, 'pull_request', '8', 'mentions', 5)"
    )
    yield migrated_database


def make(kind: str, id_: str, text: str = "Faster start") -> Result:
    return Result(kind, NAME, id_, datetime(2020, 5, 1, tzinfo=UTC), text, 0.5)


def collect(monkeypatch, *found: Result, code: tuple = ()) -> list[Source]:
    monkeypatch.setattr(context, "search", lambda question, way, limit, queries, repo: list(found))
    monkeypatch.setattr(
        context, "search_code", lambda question, way, limit, queries, repo: list(code)
    )
    return context.collect("Why?")


def test_pull_request_replaces_its_commit_and_takes_its_place(conn, monkeypatch) -> None:
    sources = collect(
        monkeypatch, make("commit", "abc"), make("commit", "def"), make("pull request", "7")
    )

    assert [source.label for source in sources] == ["PR 7", "issue 5", "commit def"]


def test_commit_stays_if_its_pull_request_is_not_found(conn, monkeypatch) -> None:
    assert collect(monkeypatch, make("commit", "abc"))[0].label == "commit abc"


@pytest.mark.parametrize(
    ("number", "state"),
    [
        ("7", "[PR 7] merged 2020-06-02\n"),
        ("8", "[PR 8] opened 2020-05-01, closed without merging\n"),
        ("9", "[PR 9] opened 2020-05-01, not merged yet\n"),
    ],
)
def test_pull_request_has_its_state(conn, monkeypatch, number: str, state: str) -> None:
    source = collect(monkeypatch, make("pull request", number))[0]

    assert source.text.startswith(state)


def test_closed_issue_follows_its_record_once(conn, monkeypatch) -> None:
    conn.execute("DELETE FROM links WHERE kind = 'part_of'")

    sources = collect(monkeypatch, make("pull request", "7"), make("commit", "abc"))

    assert [source.label for source in sources] == ["PR 7", "issue 5", "commit abc"]
    assert sources[1].text == "[issue 5] solved by PR 7\nSlow start\nIt takes a minute"
    assert sources[1].url == "https://github.com/pallets/flask/issues/5"


def test_only_accepted_texts_are_trusted(conn, monkeypatch) -> None:
    code = CodeResult(NAME, "app.py", "load(path)", 3, 9, "def load(path): ...", 0.5)
    found = [make("pull request", number) for number in "789"] + [make("commit", "def")]

    sources = collect(monkeypatch, *found, code=(code,))

    assert [source.label for source in sources if source.from_anybody] == [
        "issue 5",
        "PR 8",
        "PR 9",
    ]


def test_mentioned_issue_is_not_added(conn, monkeypatch) -> None:
    sources = collect(monkeypatch, make("pull request", "8"))

    assert [source.label for source in sources] == ["PR 8"]


def test_code_comes_after_the_history(conn, monkeypatch) -> None:
    code = CodeResult(NAME, "app.py", "load(path)", 3, 9, "def load(path): ...", 0.5)

    sources = collect(monkeypatch, make("commit", "def"), code=(code,))

    assert [source.label for source in sources] == ["commit def", "code app.py:3-9"]
    assert sources[1].text == "[code app.py:3-9] current code\nload(path)\ndef load(path): ..."


def test_only_eight_records_are_taken_and_long_texts_are_cut(conn, monkeypatch) -> None:
    many = [make("commit", f"c{number}") for number in range(12)]
    assert len(collect(monkeypatch, *many)) == 8

    [source] = collect(monkeypatch, make("commit", "def", "x" * 5000))
    assert source.text.count("x") == 1500


def test_long_text_gives_way_to_shorter_ones() -> None:
    sources = [Source(name, "", "", "x" * size) for name, size in [("a", 5), ("b", 9), ("c", 4)]]

    assert [source.label for source in fit(sources, 10)] == ["a", "c"]
