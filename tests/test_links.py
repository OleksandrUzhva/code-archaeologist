import httpx2
import psycopg
import pytest

from archaeologist import github, sync
from archaeologist.links import find_references, save_pull_commits, save_text_links

NAME = "pallets/flask"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Fix crash on empty name (#5900)", {5900: "mentions"}),
        # Only the database knows that there is no issue with this number.
        ("Use color #336699 for links", {336699: "mentions"}),
        ("See pallets/werkzeug#2100", {}),
        ("Fixes #45, closes #46", {45: "closes", 46: "closes"}),
        ("Merge pull request #7 from anna/fix", {7: "mentions"}),
        ("RESOLVED: #45", {45: "closes"}),
        ("fixes\n#45", {45: "closes"}),
        ("prefixes #45", {45: "mentions"}),
        ("#45 again, so this fixes #45, see #45", {45: "closes"}),
        ("pallets/flask#45 and Pallets/Flask#46", {45: "mentions", 46: "mentions"}),
        ("closes https://github.com/pallets/flask/issues/45", {45: "closes"}),
        ("https://github.com/pallets/flask/pull/45#issuecomment-99", {45: "mentions"}),
        ("https://github.com/pallets/jinja/issues/45", {}),
        ("color #123abc, it&#39;s, page#45, docs/#45, # 45, #", {}),
        ('<a href="https://github.com/pypa/build/issues/45">#45</a>', {}),
        ('<a href="https://github.com/pallets/flask/issues/45">#45</a>', {45: "mentions"}),
        ("[#45](https://github.com/pypa/build/issues/45)", {}),
        ("[`#45`](https://github.com/pypa/build/issues/45), [see #46]", {46: "mentions"}),
        ("", {}),
    ],
)
def test_find_references(text: str, expected: dict[int, str]) -> None:
    assert find_references(text, NAME) == expected


@pytest.fixture
def conn(migrated_database: psycopg.Connection) -> psycopg.Connection:
    """Save commit abc, issue 45 and pull request 46."""
    conn = migrated_database
    conn.autocommit = True
    assert sync.get_repo_id(conn, NAME) == 1
    conn.execute("INSERT INTO commits VALUES (1, 'abc', 'Anna', now(), now(), 'Check name (#46)')")
    conn.execute(
        "INSERT INTO issues (repo_id, number, title, state, created_at)"
        " VALUES (1, 45, 'Crash', 'open', now())"
    )
    conn.execute(
        "INSERT INTO pull_requests (repo_id, number, title, body, state, created_at)"
        " VALUES (1, 46, 'Check name', 'fixes #45, not #99. This is #46', 'open', now())"
    )
    return conn


def read_links(conn: psycopg.Connection) -> list[tuple]:
    return conn.execute(
        "SELECT source_kind, source_id, kind, target_number FROM links ORDER BY 1, 2, 3, 4"
    ).fetchall()


def test_text_links_lead_from_commit_to_issue(conn: psycopg.Connection) -> None:
    for _ in range(2):  # the second run must not create duplicates
        assert save_text_links(conn, 1, NAME) == {"mentions": 1, "closes": 1}

    # There is no item 99, and a link from 46 to itself is useless.
    assert read_links(conn) == [
        ("commit", "abc", "mentions", 46),
        ("pull_request", "46", "closes", 45),
    ]


def test_link_disappears_when_the_text_was_edited(conn: psycopg.Connection) -> None:
    save_text_links(conn, 1, NAME)
    conn.execute("INSERT INTO links VALUES (1, 'commit', 'abc', 'part_of', 46)")
    conn.execute("UPDATE pull_requests SET body = NULL")

    save_text_links(conn, 1, NAME)

    # Links from GitHub do not depend on the text, so they stay.
    assert read_links(conn) == [("commit", "abc", "mentions", 46), ("commit", "abc", "part_of", 46)]


def test_merge_inside_a_fork_is_not_a_link(conn: psycopg.Connection) -> None:
    """The same words lead to a pull request of the project when they are in a commit."""
    conn.execute("UPDATE commits SET message = 'Merge pull request #46 from anna/fix'")
    conn.execute(
        "UPDATE pull_requests SET title = 'Merge pull request #45 from pallets/master', body = NULL"
    )

    save_text_links(conn, 1, NAME)

    assert read_links(conn) == [("commit", "abc", "mentions", 46)]


def make_pulls_client(*pulls: dict, rest: list[dict] | None = None) -> httpx2.Client:
    def answer(request: httpx2.Request) -> httpx2.Response:
        if request.url.path != "/graphql":
            assert request.url.path == "/repos/pallets/flask/pulls/46/commits"
            return httpx2.Response(200, json=rest)
        connection = {"pageInfo": {"hasNextPage": False}, "nodes": list(pulls)}
        return httpx2.Response(200, json={"data": {"repository": {"pullRequests": connection}}})

    return httpx2.Client(base_url=github.API_URL, transport=httpx2.MockTransport(answer))


def make_pull(number: int, *shas: str, has_more: bool = False) -> dict:
    nodes = [{"commit": {"oid": sha}} for sha in shas]
    return {"number": number, "commits": {"pageInfo": {"hasNextPage": has_more}, "nodes": nodes}}


def test_commits_are_linked_to_saved_pull_requests(conn: psycopg.Connection) -> None:
    client = make_pulls_client(make_pull(46, "abc", "squashed"), make_pull(99, "abc"))

    for _ in range(2):
        assert save_pull_commits(conn, client, 1, NAME) == 2

    assert read_links(conn) == [
        ("commit", "abc", "part_of", 46),
        ("commit", "squashed", "part_of", 46),
    ]


def test_long_pull_request_is_read_separately(conn: psycopg.Connection) -> None:
    client = make_pulls_client(
        make_pull(46, "first", has_more=True), rest=[{"sha": "first"}, {"sha": "abc"}]
    )

    assert save_pull_commits(conn, client, 1, NAME) == 2
