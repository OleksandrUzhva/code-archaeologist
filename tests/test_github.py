"""Nothing here calls the real GitHub: a fake transport answers the requests."""

from collections.abc import Callable

import httpx2
import psycopg
import pytest

from archaeologist import github, sync
from archaeologist.sync_github import (
    add_missing_targets,
    save_comments,
    save_issues,
    sync_github,
)

DATE = "2026-03-01T10:00:00Z"


@pytest.fixture(autouse=True)
def no_pauses(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(github.send.retry, "sleep", lambda seconds: None)


def make_client(answer: Callable[[httpx2.Request], httpx2.Response]) -> httpx2.Client:
    return httpx2.Client(base_url=github.API_URL, transport=httpx2.MockTransport(answer))


def answer_in_turn(*responses: httpx2.Response | Exception) -> tuple[httpx2.Client, list]:
    """Give the prepared responses one by one and record the requests."""
    queue, requests = list(responses), []

    def answer(request: httpx2.Request) -> httpx2.Response:
        requests.append(request)
        response = queue.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    return make_client(answer), requests


def make_issue(number: int, **changes) -> dict:
    return {
        "number": number,
        "title": "Crash",
        "body": "It fails",
        "user": {"login": "anna"},
        "state": "open",
        "created_at": DATE,
        "closed_at": None,
    } | changes


def make_comment(id: int, number: int, **changes) -> dict:
    return {
        "id": id,
        "issue_url": f"https://api.github.com/repos/example/shop/issues/{number}",
        "user": {"login": "ivan"},
        "body": "Because of the empty name",
        "created_at": DATE,
    } | changes


def make_pulls(*pulls: dict, next_cursor: str | None = None) -> httpx2.Response:
    page_info = {"hasNextPage": next_cursor is not None, "endCursor": next_cursor}
    connection = {"pageInfo": page_info, "nodes": list(pulls)}
    return httpx2.Response(200, json={"data": {"repository": {"pullRequests": connection}}})


def make_pull(number: int, *review_ids: int, has_more: bool = False) -> dict:
    reviews = [
        {"fullDatabaseId": str(id), "author": None, "body": "Good", "submittedAt": DATE}
        for id in review_ids
    ]
    return {
        "number": number,
        "reviews": {"pageInfo": {"hasNextPage": has_more}, "nodes": reviews},
        "commits": {"pageInfo": {"hasNextPage": False}, "nodes": [{"commit": {"oid": "abc"}}]},
    }


# Requests


def test_client_sends_the_token() -> None:
    with github.create_client("secret") as client:
        assert client.headers["Authorization"] == "Bearer secret"


def test_all_pages_are_read() -> None:
    link = {"Link": f'<{github.API_URL}/repositories/1/issues?page=2>; rel="next"'}
    client, requests = answer_in_turn(
        httpx2.Response(200, json=[{"number": 1}], headers=link),
        httpx2.Response(200, json=[{"number": 2}]),
    )

    pages = list(github.read_issues(client, "example/shop"))

    assert pages == [[{"number": 1}], [{"number": 2}]]
    assert requests[0].url.params["state"] == "all"
    assert requests[0].url.params["per_page"] == "100"
    assert str(requests[1].url) == f"{github.API_URL}/repositories/1/issues?page=2"


def test_temporary_failure_is_repeated() -> None:
    client, requests = answer_in_turn(
        httpx2.Response(502), httpx2.ReadTimeout("slow"), httpx2.Response(200, json=[])
    )

    assert list(github.read_issues(client, "example/shop")) == [[]]
    assert len(requests) == 3


def test_unknown_repository_is_not_repeated() -> None:
    client, requests = answer_in_turn(httpx2.Response(404))

    with pytest.raises(httpx2.HTTPStatusError):
        list(github.read_issues(client, "example/shop"))
    assert len(requests) == 1


@pytest.mark.parametrize(
    "refusal",
    [
        httpx2.Response(403, headers={"x-ratelimit-remaining": "0", "x-ratelimit-reset": "99"}),
        httpx2.Response(429, headers={"retry-after": "30"}),
        httpx2.Response(403, json={"message": "You have exceeded a secondary rate limit"}),
    ],
)
def test_rate_limit_stops_without_repeating(refusal: httpx2.Response) -> None:
    client, requests = answer_in_turn(refusal)

    with pytest.raises(github.RateLimitError, match="accepts requests again at"):
        list(github.read_issues(client, "example/shop"))
    assert len(requests) == 1


def test_missing_access_is_not_called_a_rate_limit() -> None:
    client, _ = answer_in_turn(httpx2.Response(403, json={"message": "Forbidden"}))

    with pytest.raises(httpx2.HTTPStatusError):
        list(github.read_issues(client, "example/shop"))


def test_graphql_errors_are_noticed_despite_status_200() -> None:
    limit = {"errors": [{"type": "RATE_LIMITED", "message": "API rate limit exceeded"}]}
    other = {"errors": [{"type": "NOT_FOUND", "message": "No such repository"}]}
    client, _ = answer_in_turn(httpx2.Response(200, json=limit), httpx2.Response(200, json=other))

    with pytest.raises(github.RateLimitError):
        list(github.read_reviews(client, "example/shop"))
    with pytest.raises(RuntimeError, match="No such repository"):
        list(github.read_reviews(client, "example/shop"))


def test_reviews_are_read_from_all_pages() -> None:
    client, requests = answer_in_turn(
        make_pulls(make_pull(46, 1, 2), next_cursor="abc"), make_pulls(make_pull(47, 3))
    )

    pages = list(github.read_reviews(client, "example/shop"))

    assert [[(r["id"], r["number"]) for r in page] for page in pages] == [
        [(1, 46), (2, 46)],
        [(3, 47)],
    ]
    assert b'"after":"abc"' in requests[1].content.replace(b" ", b"")


def test_pull_request_with_many_reviews_is_read_separately() -> None:
    client, requests = answer_in_turn(
        make_pulls(make_pull(46, 1, has_more=True)),
        httpx2.Response(200, json=[{"id": 1}, {"id": 2}]),
    )

    [page] = github.read_reviews(client, "example/shop")

    assert page == [{"id": 1, "number": 46}, {"id": 2, "number": 46}]
    assert requests[1].url.path == "/repos/example/shop/pulls/46/reviews"


# Saving


@pytest.fixture
def conn(migrated_database: psycopg.Connection) -> psycopg.Connection:
    migrated_database.autocommit = True
    assert sync.get_repo_id(migrated_database, "example/shop") == 1
    return migrated_database


def test_issues_and_pull_requests_get_into_their_tables(conn: psycopg.Connection) -> None:
    pull = make_issue(46, pull_request={"merged_at": DATE}, state="closed")

    assert save_issues(conn, 1, [[make_issue(45), pull]]) == {"issues": 1, "pull requests": 1}

    assert conn.execute("SELECT number, author FROM issues").fetchall() == [(45, "anna")]
    rows = conn.execute("SELECT number, merged_at IS NOT NULL FROM pull_requests").fetchall()
    assert rows == [(46, True)]


def test_known_issue_is_updated(conn: psycopg.Connection) -> None:
    save_issues(conn, 1, [[make_issue(45)]])
    save_issues(conn, 1, [[make_issue(45, title="Crash on empty name", state="closed")]])

    rows = conn.execute("SELECT title, state FROM issues").fetchall()

    assert rows == [("Crash on empty name", "closed")]


def test_saved_pages_stay_after_a_failure(conn: psycopg.Connection) -> None:
    def pages():
        yield [make_issue(45)]
        raise github.RateLimitError("later")

    with pytest.raises(github.RateLimitError):
        save_issues(conn, 1, pages())

    assert conn.execute("SELECT number FROM issues").fetchall() == [(45,)]


def test_comment_without_known_target_is_skipped(conn: psycopg.Connection) -> None:
    save_issues(conn, 1, [[make_issue(45)]])
    page = [make_comment(1, 45), make_comment(2, 99)]

    assert save_comments(conn, 1, "discussion", [page]) == (1, 1)

    assert conn.execute("SELECT id, number FROM comments").fetchall() == [(1, 45)]


def test_target_missing_from_the_list_is_loaded_by_number(conn: psycopg.Connection) -> None:
    here, elsewhere = (f"{github.API_URL}/repos/{name}" for name in ("example/shop", "other/blog"))
    client, requests = answer_in_turn(
        httpx2.Response(200, json=make_issue(46, repository_url=here, user={"login": "ghost"})),
        httpx2.Response(404),
        httpx2.Response(200, json=make_issue(7, repository_url=elsewhere)),
    )
    pages = [[make_comment(1, 46), make_comment(2, 47), make_comment(3, 48)], [make_comment(4, 47)]]

    pages = add_missing_targets(conn, client, 1, "example/shop", pages)

    assert save_comments(conn, 1, "discussion", pages) == (1, 3)
    assert conn.execute("SELECT number FROM issues").fetchall() == [(46,)]
    assert [r.url.path.rsplit("/")[-1] for r in requests] == ["46", "47", "48"]


def test_review_without_text_is_not_saved(conn: psycopg.Connection) -> None:
    save_issues(conn, 1, [[make_issue(45)]])
    page = [
        {"id": 1, "number": 45, "user": None, "body": "", "submitted_at": DATE},
        {"id": 2, "number": 45, "user": None, "body": "Good", "submitted_at": DATE},
    ]

    assert save_comments(conn, 1, "review", [page]) == (1, 0)

    assert conn.execute("SELECT id FROM comments").fetchall() == [(2,)]


def test_deleted_accounts_and_forbidden_characters(conn: psycopg.Connection) -> None:
    save_issues(conn, 1, [[make_issue(45)]])
    page = [
        make_comment(1, 45, user={"login": "ghost"}, body="zero \0 byte"),
        make_comment(2, 45, user=None, body="half of an emoji \ud83d"),
    ]

    save_comments(conn, 1, "discussion", [page])

    rows = conn.execute("SELECT author, body FROM comments ORDER BY id").fetchall()
    assert rows == [(None, "zero \ufffd byte"), (None, "half of an emoji ?")]


def test_everything_is_saved_once_after_two_runs(conn: psycopg.Connection) -> None:
    def answer(request: httpx2.Request) -> httpx2.Response:
        if request.url.path == "/graphql":
            return make_pulls(make_pull(46, 1))
        pull_url = {"issue_url": None, "pull_request_url": "https://api.github.com/x/pulls/46"}
        replies = {
            "/repos/example/shop/issues": [
                make_issue(45),
                make_issue(46, pull_request={"merged_at": None}),
            ],
            "/repos/example/shop/issues/comments": [make_comment(1, 45)],
            "/repos/example/shop/pulls/comments": [make_comment(1, 46, **pull_url)],
        }
        return httpx2.Response(200, json=replies[request.url.path])

    for _ in range(2):
        assert sync_github(conn, make_client(answer), 1, "example/shop") == {
            "issues": 1,
            "pull requests": 1,
            "discussion comments": 1,
            "code comments": 1,
            "review comments": 1,
            "issues and pull requests missing from the list": 0,
            "skipped comments": 0,
            "commits in pull requests": 0,
        }

    rows = conn.execute("SELECT kind, id, number FROM comments ORDER BY kind").fetchall()
    assert rows == [("code", 1, 46), ("discussion", 1, 45), ("review", 1, 46)]
