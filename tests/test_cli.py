from datetime import date, datetime
from pathlib import Path

import httpx2
import psycopg
import pytest

from archaeologist import cli
from archaeologist.agent import AgentError, Investigation
from archaeologist.answer import Reply, Statement
from archaeologist.claude import ClaudeError
from archaeologist.context import Source
from archaeologist.rerank import RerankerError
from archaeologist.run_log import RunLog
from archaeologist.search import CodeResult, Filters, Result
from archaeologist.signals import Companion, LinkedIssue

LOG = RunLog(Path("run.jsonl"))


@pytest.fixture(autouse=True)
def saved_repository(monkeypatch):
    """The commands that need a repository get it without the database."""
    monkeypatch.setattr(cli, "choose_repository", lambda name: name or "pallets/flask")


def run(monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["archaeologist", *args])
    cli.main()


def test_summarize_passes_commits_and_repository(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(cli, "summarize_all", lambda repo, shas: calls.append((repo, shas)) or [])

    run(monkeypatch, "summarize", "abc", "def", "--repo", "/code")

    assert calls == [("/code", ["abc", "def"])]
    assert "Done: 2, skipped: 0" in capsys.readouterr().out


def test_skipped_commit_gives_error_exit_code(monkeypatch, capsys):
    monkeypatch.setattr(cli, "summarize_all", lambda repo, shas: ["def"])

    with pytest.raises(SystemExit) as stop:
        run(monkeypatch, "summarize", "abc", "def")

    assert stop.value.code == 1
    assert "Done: 1, skipped: 1" in capsys.readouterr().out


def test_unavailable_model_gives_clear_message(monkeypatch):
    def fail(repo, shas):
        raise httpx2.ConnectError("refused")

    monkeypatch.setattr(cli, "summarize_all", fail)

    with pytest.raises(SystemExit, match="The model is unavailable: refused"):
        run(monkeypatch, "summarize", "abc")


def test_index_explains_that_the_model_is_unavailable(monkeypatch):
    def fail():
        raise httpx2.ConnectError("refused")

    monkeypatch.setattr(cli, "index", fail)

    with pytest.raises(SystemExit, match="embedding model is unavailable: refused.*run index"):
        run(monkeypatch, "index")


def test_search_prints_results_with_links(monkeypatch, capsys):
    result = Result(
        "commit", "pallets/flask", "abc", datetime(2020, 5, 1), "Remove cache\n\nWhy", 0.274
    )
    monkeypatch.setattr(cli, "search", lambda question, filters, way, repo: [result])

    run(monkeypatch, "search", "почему убрали кэш?")

    assert capsys.readouterr().out == (
        " 1. 0.274  2020-05-01  Remove cache\n    https://github.com/pallets/flask/commit/abc\n"
    )


def test_search_without_embeddings_suggests_to_run_index(monkeypatch):
    monkeypatch.setattr(cli, "search", lambda question, filters, way, repo: [])

    with pytest.raises(SystemExit, match="Run: archaeologist index"):
        run(monkeypatch, "search", "why?")


@pytest.mark.parametrize("name, args", [("sync", ["."]), ("index", []), ("search", ["why?"])])
@pytest.mark.parametrize(
    "error, message",
    [
        (psycopg.OperationalError("refused"), "The database is unavailable: refused"),
        (psycopg.errors.UndefinedColumn("no column"), "Run: alembic upgrade head"),
    ],
)
def test_database_errors_give_clear_messages(monkeypatch, name, args, error, message):
    def fail(*_, **__):
        raise error

    monkeypatch.setattr(cli, name, fail)

    with pytest.raises(SystemExit, match=message):
        run(monkeypatch, name, *args)


def test_search_passes_the_filters(monkeypatch):
    calls = []
    monkeypatch.setattr(
        cli, "search", lambda question, filters, way, repo: calls.append(filters) or []
    )
    options = ["--author", "Anna", "--since", "2021-01-01", "--until", "2021-12-31"]

    with pytest.raises(SystemExit, match="match the filters"):
        run(monkeypatch, "search", "why?", *options, "--file", "app.py")

    assert calls == [Filters("Anna", date(2021, 1, 1), date(2021, 12, 31), "app.py")]


def test_wrong_date_gives_clear_message(monkeypatch, capsys):
    with pytest.raises(SystemExit):
        run(monkeypatch, "search", "why?", "--since", "2021")

    assert "2021 is not a date like 2021-12-31" in capsys.readouterr().err


SOURCE = Source("PR 7", "Faster", "https://github.com/pallets/flask/pull/7", "[PR 7] Faster")
LINK = "- PR 7: Faster\n  https://github.com/pallets/flask/pull/7\n"


def test_ask_prints_statements_with_quotes_and_links(monkeypatch, capsys):
    statements = [
        Statement("It was slow", "slow start", SOURCE, True),
        Statement("It is fast", "made up", SOURCE, False),
    ]
    monkeypatch.setattr(
        cli, "answer_question", lambda question, model, repo, saving: Reply(statements, [SOURCE])
    )

    run(monkeypatch, "ask", "why?")

    assert capsys.readouterr().out == (
        'It was slow [PR 7]\n  "slow start"\n'
        'It is fast [PR 7]\n  "made up"\n'
        "  WARNING: this quote is not in the source, do not trust the statement\n"
        "\nSources:\n" + LINK
    )


def test_ask_warns_about_a_text_that_nobody_accepted(monkeypatch, capsys):
    issue = Source("issue 5", "Slow", "https://example.com", "It is slow", from_anybody=True)
    statements = [Statement("Slow", "It is slow", issue, True), Statement("x", "y", SOURCE, True)]
    monkeypatch.setattr(
        cli, "answer_question", lambda question, model, repo, saving: Reply(statements, [SOURCE])
    )

    run(monkeypatch, "ask", "why?")

    output = capsys.readouterr().out
    assert output.startswith('Slow [issue 5]\n  "It is slow"\n  NOTE: nobody has accepted')
    assert output.count("NOTE") == 1


def test_ask_admits_that_there_is_no_answer(monkeypatch, capsys):
    monkeypatch.setattr(
        cli, "answer_question", lambda question, model, repo, saving: Reply([], [SOURCE])
    )

    run(monkeypatch, "ask", "why?")

    output = capsys.readouterr().out
    assert output.startswith("The history that was found does not answer this question.")
    assert output.endswith("The closest sources:\n" + LINK)


def test_ask_says_that_the_answer_was_saved(monkeypatch, capsys):
    asked = []

    def answer(question, model, repo, saving):
        asked.append(saving.fresh)
        return Reply([], [SOURCE], None if saving.fresh else datetime(2026, 5, 1))

    monkeypatch.setattr(cli, "answer_question", answer)

    run(monkeypatch, "ask", "why?")
    assert capsys.readouterr().out.startswith("Saved answer from 2026-05-01")
    run(monkeypatch, "ask", "why?", "--fresh")
    assert "Saved answer" not in capsys.readouterr().out
    assert asked == [False, True]


def test_ask_without_records_suggests_to_run_index(monkeypatch):
    monkeypatch.setattr(cli, "answer_question", lambda question, model, repo, saving: Reply([], []))

    with pytest.raises(SystemExit, match="Run: archaeologist index"):
        run(monkeypatch, "ask", "why?")


def test_ask_explains_that_the_model_is_unavailable(monkeypatch):
    def fail(question, model, repo, saving):
        raise httpx2.ConnectError("refused")

    monkeypatch.setattr(cli, "answer_question", fail)

    with pytest.raises(SystemExit, match="The model is unavailable: refused"):
        run(monkeypatch, "ask", "why?")


def test_search_prints_code_with_links(monkeypatch, capsys):
    result = CodeResult("pallets/flask", "src/app.py", "load(path)", 51, 100, "x = 1", 0.314)
    monkeypatch.setattr(cli, "search_code", lambda question, way, repo: [result])

    run(monkeypatch, "search", "--code", "how?")

    assert capsys.readouterr().out == (
        " 1. 0.314  src/app.py, lines 51-100\n"
        "    load(path)\n"
        "    https://github.com/pallets/flask/blob/HEAD/src/app.py#L51-L100\n"
    )


def test_search_in_code_rejects_filters(monkeypatch):
    with pytest.raises(SystemExit, match="filters do not work with --code"):
        run(monkeypatch, "search", "--code", "how?", "--author", "Anna")


def test_search_without_code_suggests_what_to_run(monkeypatch):
    monkeypatch.setattr(cli, "search_code", lambda question, way, repo: [])

    with pytest.raises(SystemExit, match="Run: archaeologist sync"):
        run(monkeypatch, "search", "--code", "how?")


@pytest.mark.parametrize("args", [[], ["--code"]])
def test_search_by_words_explains_that_nothing_was_found(monkeypatch, args):
    calls = []
    monkeypatch.setattr(cli, "search", lambda question, filters, way, repo: calls.append(way) or [])
    monkeypatch.setattr(cli, "search_code", lambda question, way, repo: calls.append(way) or [])

    with pytest.raises(SystemExit, match="have these words|has these words"):
        run(monkeypatch, "search", "--by", "words", *args, "how?")

    assert calls == ["words"]


def test_search_uses_the_best_way_by_default(monkeypatch):
    calls = []
    monkeypatch.setattr(cli, "search", lambda question, filters, way, repo: calls.append(way) or [])

    with pytest.raises(SystemExit):
        run(monkeypatch, "search", "why?")

    assert calls == ["best"]


@pytest.mark.parametrize(
    "name, args",
    [("search", ["search"]), ("search_code", ["search", "--code"])],
)
def test_missing_reranker_is_explained(monkeypatch, name, args):
    def fail(*_, **__):
        raise RerankerError("refused")

    monkeypatch.setattr(cli, name, fail)

    with pytest.raises(
        SystemExit, match="reranker is unavailable: refused.*start_reranker.*--by both"
    ):
        run(monkeypatch, *args, "why?")


@pytest.mark.parametrize(
    "args, model",
    [([], "claude"), (["--model", "claude"], "claude"), (["--model", "local"], "local")],
)
def test_ask_passes_the_model_and_explains_its_failure(monkeypatch, args, model):
    calls = []

    def fail(question, model, repo, saving):
        calls.append(model)
        raise ClaudeError("limit reached")

    monkeypatch.setattr(cli, "answer_question", fail)

    with pytest.raises(SystemExit, match="Claude is unavailable: limit reached"):
        run(monkeypatch, "ask", *args, "why?")
    assert calls == [model]


@pytest.mark.parametrize(
    "name, args",
    [
        ("search", ["search"]),
        ("search_code", ["search", "--code"]),
        ("answer_question", ["ask"]),
    ],
)
def test_repository_is_passed_to_the_search(monkeypatch, name, args):
    repos = []

    def find(*_, repo=None, **__):
        repos.append(repo or _[-1])
        raise RerankerError("stop")

    monkeypatch.setattr(cli, name, find)

    for options in ([], ["--repo", "mutmut"]):
        with pytest.raises(SystemExit):
            run(monkeypatch, *args, "why?", *options)

    assert repos == ["pallets/flask", "mutmut"]


@pytest.mark.parametrize("args", [["search"], ["search", "--code"], ["ask"]])
def test_missing_choice_of_a_repository_is_explained(monkeypatch, args):
    def fail(name):
        raise ValueError("Choose a repository with --repo: a, b")

    monkeypatch.setattr(cli, "choose_repository", fail)

    with pytest.raises(SystemExit, match="Choose a repository"):
        run(monkeypatch, *args, "why?")


@pytest.mark.parametrize(
    ("complete", "warning"),
    [
        (True, ""),
        (False, "\nWARNING: a limit stopped the investigation, the answer can be incomplete\n"),
    ],
)
def test_investigate_prints_the_answer(monkeypatch, capsys, complete, warning):
    calls = []
    found = Investigation("It is faster.", complete, 12000, 900)
    monkeypatch.setattr(cli, "investigate", lambda *args: calls.append(args) or found)
    monkeypatch.setattr(cli, "create_log", lambda: LOG)

    run(monkeypatch, "investigate", "why?", "--repo", "/code", "--model", "local")

    assert calls == [("why?", "/code", "local", LOG)]
    printed = capsys.readouterr()
    assert printed.err == "Log: run.jsonl\n"
    assert printed.out == f"It is faster.\n{warning}\nTokens: 12000 in, 900 out\n"


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (ClaudeError("not signed in"), "Claude is unavailable: not signed in.*--model local"),
        (httpx2.ConnectError("refused"), "The model is unavailable: refused"),
        (AgentError("The model returned an empty answer"), "The investigation failed: The model"),
        (ValueError("not a GitHub repository"), "The investigation failed: not a GitHub"),
    ],
)
def test_investigate_explains_failures(monkeypatch, error, message):
    def fail(*args):
        raise error

    monkeypatch.setattr(cli, "investigate", fail)
    monkeypatch.setattr(cli, "create_log", lambda: LOG)

    with pytest.raises(SystemExit, match=message):
        run(monkeypatch, "investigate", "why?")


@pytest.mark.parametrize(
    ("enough", "warning"),
    [
        (True, ""),
        (False, "\nWARNING: the critic is not satisfied. Not proved: the removal\n"),
    ],
)
def test_team_shows_what_is_not_proved(monkeypatch, capsys, enough, warning):
    calls = []
    state = {
        "answer": "It is faster.",
        "enough": enough,
        "missing": "the removal",
        "returns": 0,
        "input_tokens": 100000,
        "output_tokens": 9000,
    }
    monkeypatch.setattr(cli, "create_id", lambda: "1a2b3c4d")
    monkeypatch.setattr(cli, "create_reporter", lambda: print)
    monkeypatch.setattr(cli, "investigate_together", lambda *args: calls.append(args) or state)
    monkeypatch.setattr(cli, "continue_investigation", lambda *args: calls.append(args) or state)

    run(monkeypatch, "investigate", "why?", "--team", "--repo", "/code")

    assert calls == [("why?", "/code", "claude", "1a2b3c4d", cli.ask_to_search_more, print)]
    printed = capsys.readouterr()
    assert printed.err == "If it stops, run: archaeologist investigate --continue 1a2b3c4d\n"
    assert printed.out == f"It is faster.\n{warning}\nTokens: 100000 in, 9000 out\n"

    run(monkeypatch, "investigate", "--continue", "1a2b3c4d", "--yes")

    assert calls[1:] == [("1a2b3c4d", cli.always_agree, print)]
    assert capsys.readouterr().out == printed.out


@pytest.mark.parametrize(
    ("typed", "decision"), [("y", True), (" YES ", True), ("n", False), ("", False)]
)
def test_only_a_clear_yes_allows_one_more_search(monkeypatch, capsys, typed, decision):
    monkeypatch.setattr("builtins.input", lambda: typed)
    request = {"question": "Why?", "found": "PR 5 is merged", "missing": "the removal"}

    assert cli.ask_to_search_more(request) is decision

    shown = capsys.readouterr().err
    assert "Question: Why?" in shown
    assert "Already found: PR 5 is merged" in shown
    assert "Missing: the removal" in shown


def test_progress_is_apart_from_the_answer(capsys):
    cli.create_reporter()("[1] reads PR 5")

    printed = capsys.readouterr()
    assert printed.out == ""
    assert printed.err == (
        "Work in progress, the answer comes at the end:\n   0s  [1] reads PR 5\n"
    )


def test_without_a_keyboard_the_team_waits(monkeypatch):
    def fail(*args):
        raise EOFError

    monkeypatch.setattr(cli, "investigate_together", fail)

    with pytest.raises(SystemExit, match="waits for your decision.*--continue.*--yes"):
        run(monkeypatch, "investigate", "why?", "--team")


@pytest.mark.parametrize("arguments", [[], ["why?", "--continue", "1a2b3c4d"]])
def test_investigate_needs_either_a_question_or_an_id(monkeypatch, arguments):
    with pytest.raises(SystemExit, match="Give either a question or --continue"):
        run(monkeypatch, "investigate", *arguments)


def test_signals_show_files_that_change_together(monkeypatch, capsys):
    monkeypatch.setattr(
        cli, "find_changed_together", lambda repo, path: [Companion("test_app.py", 3, 4)]
    )

    run(monkeypatch, "signals", "--file", "app.py")

    assert capsys.readouterr().out == (
        "app.py was changed by 4 commits, together with:\n  75%    3  test_app.py\n"
    )


def test_signals_explain_that_nothing_is_found(monkeypatch):
    monkeypatch.setattr(cli, "find_changed_together", lambda repo, path: [])

    with pytest.raises(SystemExit, match="No files change together with app.py"):
        run(monkeypatch, "signals", "--file", "app.py")


def test_signals_show_issues_without_a_file(monkeypatch, capsys):
    monkeypatch.setattr(cli, "find_linked_issues", lambda repo: [LinkedIssue(5, "Slow", 2, 1)])

    run(monkeypatch, "signals")

    assert capsys.readouterr().out == "issue 5: Slow\n    commits: 2, pull requests: 1\n"
