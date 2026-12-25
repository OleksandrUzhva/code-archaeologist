"""Check that the search returns the closest commits and pull requests."""

from collections.abc import Iterator
from datetime import date

import psycopg
import pytest

from archaeologist import embed, search
from archaeologist.search import Filters

MODEL = embed.MODEL


def vector(*numbers: float) -> list[float]:
    return list(numbers) + [0] * (1024 - len(numbers))


def add_commit(conn: psycopg.Connection, sha: str, embedding: list | None, model: str | None):
    conn.execute(
        "INSERT INTO commits (repo_id, sha, author, authored_at, committed_at, message,"
        " embedding, embedding_model)"
        " VALUES (1, %s, 'Anna', '2020-05-01', now(), %s, %s::vector, %s)",
        [sha, f"Title of {sha}\n\nDetails", embedding and str(embedding), model],
    )


@pytest.fixture
def conn(
    migrated_database: psycopg.Connection, monkeypatch: pytest.MonkeyPatch
) -> Iterator[psycopg.Connection]:
    """Add one repository. The fake model turns every question into the vector (1, 0, ...)."""
    monkeypatch.setattr(search, "embed_question", lambda question, task=None: vector(1))
    migrated_database.autocommit = True
    migrated_database.execute("INSERT INTO repositories (name) VALUES ('pallets/flask')")
    yield migrated_database


def test_closest_commits_and_pull_requests_come_first(conn) -> None:
    add_commit(conn, "far", vector(0, 1), MODEL)
    add_commit(conn, "near", vector(1, 0), MODEL)
    conn.execute(
        "INSERT INTO pull_requests (repo_id, number, title, state, created_at,"
        " embedding, embedding_model) VALUES (1, 7, 'Faster', 'open', now(), %s::vector, %s)",
        [str(vector(1, 1)), MODEL],
    )

    results = search.search("What is faster?", way="meaning")

    assert [result.id for result in results] == ["near", "7", "far"]
    assert [result.score for result in results] == pytest.approx([0, 0.293, 1], abs=0.001)


def test_result_has_title_and_link(conn) -> None:
    add_commit(conn, "abc", vector(1), MODEL)
    conn.execute(
        "INSERT INTO pull_requests (repo_id, number, title, state, created_at,"
        " embedding, embedding_model) VALUES (1, 7, 'Faster', 'open', now(), %s::vector, %s)",
        [str(vector(1, 1)), MODEL],
    )

    commit, pull_request = search.search("What is faster?", way="meaning")

    assert commit.title == "Title of abc"
    assert commit.url == "https://github.com/pallets/flask/commit/abc"
    assert pull_request.title == "Faster"
    assert pull_request.url == "https://github.com/pallets/flask/pull/7"


def test_only_ten_results_are_returned(conn) -> None:
    for number in range(12):
        add_commit(conn, f"c{number:02}", vector(1, number), MODEL)

    results = search.search("What is faster?", way="meaning")

    assert [result.id for result in results] == [f"c{number:02}" for number in range(10)]


def test_missing_embeddings_and_other_models_are_skipped(conn) -> None:
    add_commit(conn, "good", vector(0, 1), MODEL)
    add_commit(conn, "empty", None, None)
    add_commit(conn, "other", vector(1), "another-model")

    assert [result.id for result in search.search("What is faster?", way="meaning")] == ["good"]


def test_question_gets_an_instruction(monkeypatch) -> None:
    sent = []
    monkeypatch.setattr(embed, "embed", lambda texts: sent.extend(texts) or [[0.5]])

    assert embed.embed_question("Why?") == [0.5]
    assert sent[0].startswith("Instruct: Given a question")
    assert sent[0].endswith("\nQuery:Why?")


def add_dated_commit(conn, sha: str, authored_at: str, author: str = "Anna") -> None:
    add_commit(conn, sha, vector(1), MODEL)
    conn.execute(
        "UPDATE commits SET authored_at = %s, author = %s WHERE sha = %s",
        [authored_at, author, sha],
    )


def add_file(conn, sha: str, path: str) -> None:
    conn.execute(
        "INSERT INTO files_changed (repo_id, commit_sha, path) VALUES (1, %s, %s)", [sha, path]
    )


def find(filters: Filters) -> list[str]:
    return sorted(result.id for result in search.search("Why?", filters, "meaning"))


def test_filter_works_before_the_ten_closest_are_chosen(conn) -> None:
    for number in range(10):
        add_dated_commit(conn, f"old{number}", "2010-05-01")
    add_commit(conn, "new", vector(0, 1), MODEL)  # farther from the question than all the others

    assert find(Filters(since=date(2020, 1, 1))) == ["new"]


def test_period_includes_its_first_and_last_day(conn) -> None:
    add_dated_commit(conn, "before", "2020-12-31 23:59:59+00")
    add_dated_commit(conn, "first", "2021-01-01 00:00:00+00")
    add_dated_commit(conn, "last", "2021-12-31 23:59:59+00")
    add_dated_commit(conn, "after", "2022-01-01 00:00:00+00")

    assert find(Filters(since=date(2021, 1, 1), until=date(2021, 12, 31))) == ["first", "last"]


def test_author_is_found_by_a_part_of_the_name_in_any_case(conn) -> None:
    add_dated_commit(conn, "a", "2020-05-01", author="David Lord")
    add_dated_commit(conn, "b", "2020-05-01", author="Armin Ronacher")

    assert find(Filters(author="david")) == ["a"]


def test_file_is_found_by_its_name_or_the_end_of_its_path(conn) -> None:
    for sha, path in [("a", "app.py"), ("b", "src/flask/app.py"), ("c", "tests/myapp.py")]:
        add_commit(conn, sha, vector(1), MODEL)
        add_file(conn, sha, path)

    assert find(Filters(file="app.py")) == ["a", "b"]
    assert find(Filters(file="flask/app.py")) == ["b"]


def test_filters_work_for_pull_requests(conn) -> None:
    add_commit(conn, "abc", None, None)
    add_file(conn, "abc", "src/app.py")
    for number, author, created in [(7, "anna", "2021-05-01"), (8, "boris", "2022-05-01")]:
        conn.execute(
            "INSERT INTO pull_requests (repo_id, number, title, author, state, created_at,"
            " embedding, embedding_model) VALUES (1, %s, 'Faster', %s, 'open', %s, %s::vector, %s)",
            [number, author, created, str(vector(1)), MODEL],
        )
    conn.execute(
        "INSERT INTO links (repo_id, source_kind, source_id, kind, target_number)"
        " VALUES (1, 'commit', 'abc', 'part_of', 7)"
    )

    assert find(Filters(file="app.py")) == ["7"]
    assert find(Filters(author="Boris")) == ["8"]
    assert find(Filters(until=date(2021, 12, 31))) == ["7"]
    assert find(Filters(author="boris", file="app.py")) == []


def test_merge_commits_are_skipped(conn) -> None:
    messages = {
        "a": "Merge pull request #7 from anna/faster",
        "b": "Merge branch '2.3.x'",
        "c": "Merge remote-tracking branch 'origin/main'",
        "d": "Merge the config with the defaults",  # an ordinary change
    }
    for sha, message in messages.items():
        add_commit(conn, sha, vector(1), MODEL)
        conn.execute("UPDATE commits SET message = %s WHERE sha = %s", [message, sha])

    assert find(Filters()) == ["d"]


def test_pull_request_has_its_description(conn) -> None:
    conn.execute(
        "INSERT INTO pull_requests (repo_id, number, title, body, state, created_at,"
        " embedding, embedding_model)"
        " VALUES (1, 7, 'Faster', 'It was slow', 'open', now(), %s::vector, %s)",
        [str(vector(1)), MODEL],
    )

    [result] = search.search("Why?", way="meaning")

    assert result.title == "Faster"
    assert result.text == "Faster\n\nIt was slow"


def test_closest_code_comes_first(conn) -> None:
    for path, embedding, model in [
        ("far.py", vector(0, 1), MODEL),
        ("near.py", vector(1), MODEL),
        ("new.py", None, None),
        ("other.py", vector(1), "another-model"),
    ]:
        conn.execute(
            "INSERT INTO code_chunks (repo_id, path, start_line, end_line, content,"
            " embedding, embedding_model) VALUES (1, %s, 51, 100, 'code', %s::vector, %s)",
            [path, embedding and str(embedding), model],
        )

    results = search.search_code("How?", "meaning")

    assert [result.path for result in results] == ["near.py", "far.py"]
    assert results[0].url == "https://github.com/pallets/flask/blob/HEAD/near.py#L51-L100"


def add_texts(conn, *messages: str) -> None:
    for number, message in enumerate(messages):
        add_commit(conn, f"c{number}", None, None)
        conn.execute("UPDATE commits SET message = %s WHERE sha = %s", [message, f"c{number}"])


def find_words(question: str, filters: Filters | None = None) -> list[str]:
    return [result.id for result in search.search(question, filters, way="words")]


def test_words_are_found_in_any_form(conn) -> None:
    add_texts(conn, "Remove the cache", "Add a template")

    assert find_words("Why were caches removed?") == ["c0"]


def test_record_with_more_words_comes_first(conn) -> None:
    add_texts(conn, "Remove a file", "Remove the slow cache", "Add a template")

    assert find_words("Why was the slow cache removed?") == ["c1", "c0"]


def test_whole_name_is_better_than_its_parts(conn) -> None:
    add_texts(conn, "Handle the first request", "Drop before_first_request")

    assert find_words("before_first_request") == ["c1", "c0"]


def test_rare_word_is_better_than_a_common_one(conn) -> None:
    # The common word is repeated, so without the weights these records would come first.
    common = ["Change the setting, change the text, change the color"] * 5
    add_texts(conn, *common, "Use the cache in templates for faster pages")

    assert find_words("Why was the cache changed?")[0] == "c5"


def test_name_after_a_dot_is_a_separate_word(conn) -> None:
    add_texts(conn, "Use request.cookies", "Support 2.3")

    assert find_words("cookies") == ["c0"]
    assert find_words("What changed in 2.3?") == ["c1"]


@pytest.mark.parametrize("question", ["Почему убрали кэш?", "why?", "", "it's \\ | & !"])
def test_question_without_common_words_finds_nothing(conn, question: str) -> None:
    add_texts(conn, "Remove the cache")

    assert find_words(question) == []


def test_words_work_with_filters_and_skip_merges(conn) -> None:
    add_texts(conn, "Merge pull request #7 from anna/cache", "Remove cache")

    assert find_words("cache") == ["c1"]
    assert find_words("cache", Filters(author="Boris")) == []


def test_words_are_found_in_pull_requests(conn) -> None:
    conn.execute(
        "INSERT INTO pull_requests (repo_id, number, title, body, state, created_at)"
        " VALUES (1, 7, 'Faster', 'Drop the cache', 'open', now()),"
        " (1, 8, 'x', NULL, 'open', now())"
    )

    assert find_words("cache") == ["7"]


def test_code_is_found_by_words_and_by_its_signature(conn) -> None:
    conn.execute(
        "INSERT INTO code_chunks (repo_id, path, signature, start_line, end_line, content)"
        " VALUES (1, 'a.py', 'Shop.open_door()', 1, 2, 'pass'), (1, 'b.py', NULL, 1, 2, 'x = 1')"
    )

    results = search.search_code("How does open_door work?", way="words")

    assert [result.path for result in results] == ["a.py"]


def test_both_ways_give_one_list(conn) -> None:
    # By meaning: a, b, c. By words: c only.
    for sha, embedding in [("a", vector(1)), ("b", vector(1, 1)), ("c", vector(0, 1))]:
        add_commit(conn, sha, embedding, MODEL)
    conn.execute("UPDATE commits SET message = 'Drop the cache' WHERE sha = 'c'")

    results = search.search("cache", way="both")

    assert [result.id for result in results] == ["c", "a", "b"]
    assert results[0].score == pytest.approx(1 / 63 + 1 / 61)


def test_record_low_in_both_lists_can_win(conn) -> None:
    for number in range(12):
        add_commit(conn, f"near{number}", vector(1), MODEL)
    add_commit(conn, "both", vector(0, 1), MODEL)
    conn.execute("UPDATE commits SET message = 'Drop the cache' WHERE sha = 'both'")

    assert search.search("Why was the cache dropped?", way="both")[0].id == "both"


def test_both_ways_use_the_filters_and_return_ten_results(conn) -> None:
    for number in range(12):
        add_dated_commit(conn, f"c{number}", "2020-05-01")
    add_dated_commit(conn, "old", "2010-05-01")

    results = search.search("Title", Filters(since=date(2020, 1, 1)), way="both")

    assert len(results) == 10
    assert "old" not in [result.id for result in results]


def test_code_is_found_in_both_ways(conn) -> None:
    for path, line, embedding, content in [
        ("a.py", 1, vector(1), "x = 1"),
        ("a.py", 9, vector(0, 1), "open_door()"),
    ]:
        conn.execute(
            "INSERT INTO code_chunks (repo_id, path, start_line, end_line, content,"
            " embedding, embedding_model) VALUES (1, %s, %s, 10, %s, %s::vector, %s)",
            [path, line, content, str(embedding), MODEL],
        )

    results = search.search_code("open_door", way="both")

    assert [result.start_line for result in results] == [9, 1]


def test_reranker_puts_the_best_answer_first(conn, monkeypatch) -> None:
    for sha, embedding in [("a", vector(1)), ("b", vector(1, 1)), ("c", vector(0, 1))]:
        add_commit(conn, sha, embedding, MODEL)
    asked = []

    def score(question: str, texts: list[str]) -> list[float]:
        asked.append((question, len(texts)))
        return [5.0 if "Title of b" in text else -1.0 for text in texts]

    monkeypatch.setattr(search.rerank, "score", score)

    results = search.search("Why?", limit=2)

    assert [(result.id, result.score) for result in results] == [("b", 5.0), ("a", -1.0)]
    assert asked == [("Why?", 3)]


def test_reranker_reads_code_with_its_path_and_signature(conn, monkeypatch) -> None:
    conn.execute(
        "INSERT INTO code_chunks (repo_id, path, signature, start_line, end_line, content,"
        " embedding, embedding_model) VALUES (1, 'a.py', 'load()', 1, 2, 'pass', %s::vector, %s)",
        [str(vector(1)), MODEL],
    )
    sent = []
    monkeypatch.setattr(
        search.rerank, "score", lambda question, texts: sent.extend(texts) or [1.0] * len(texts)
    )

    [result] = search.search_code("How?")

    assert result.signature == "load()"
    assert sent == ["a.py\nload()\npass"]


def test_queries_add_candidates_but_the_question_stays(conn, monkeypatch) -> None:
    add_texts(conn, "Nested blueprints", "Drop the cache", "Add a template")
    asked = []
    monkeypatch.setattr(
        search.rerank, "score", lambda question, texts: asked.append(question) or [1.0] * len(texts)
    )

    results = search.search("Why was the cache dropped?", queries=["blueprints"])

    assert {result.id for result in results} == {"c0", "c1"}
    assert asked == ["Why was the cache dropped?"]


def test_queries_add_candidates_in_code(conn) -> None:
    conn.execute(
        "INSERT INTO code_chunks (repo_id, path, start_line, end_line, content)"
        " VALUES (1, 'a.py', 1, 2, 'open_door()'), (1, 'b.py', 1, 2, 'close_window()')"
    )

    results = search.search_code("open_door", "both", queries=["close_window"])

    assert {result.path for result in results} == {"a.py", "b.py"}


@pytest.fixture
def two_repositories(conn) -> psycopg.Connection:
    """The second repository has the same words and embeddings as the first one."""
    conn.execute("INSERT INTO repositories (name) VALUES ('other/project')")
    for repo_id, sha in [(1, "ours"), (2, "theirs")]:
        conn.execute(
            "INSERT INTO commits (repo_id, sha, author, authored_at, committed_at, message,"
            " embedding, embedding_model)"
            " VALUES (%s, %s, 'Anna', now(), now(), 'Drop the cache', %s::vector, %s)",
            [repo_id, sha, str(vector(1)), MODEL],
        )
        conn.execute(
            "INSERT INTO pull_requests (repo_id, number, title, state, created_at,"
            " embedding, embedding_model)"
            " VALUES (%s, %s, 'Drop the cache', 'open', now(), %s::vector, %s)",
            [repo_id, repo_id, str(vector(1)), MODEL],
        )
    return conn


@pytest.mark.parametrize("way", ["meaning", "words", "both"])
def test_only_the_chosen_repository_is_searched(two_repositories, way) -> None:
    found = search.search("cache", way=way, repo="pallets/flask")

    assert sorted(result.id for result in found) == ["1", "ours"]
    assert len(search.search("cache", way=way)) == 4


def test_rarity_of_words_does_not_depend_on_other_repositories(conn) -> None:
    add_texts(conn, "Drop the cache", "Drop the lock")
    before = search.search("cache", way="words", repo="pallets/flask")
    conn.execute("INSERT INTO repositories (name) VALUES ('other/project')")
    conn.execute(
        "INSERT INTO commits (repo_id, sha, author, authored_at, committed_at, message)"
        " SELECT 2, 'x' || n, 'Anna', now(), now(), 'Cache' FROM generate_series(1, 20) AS n"
    )

    after = search.search("cache", way="words", repo="pallets/flask")

    assert [result.score for result in after] == [result.score for result in before]
