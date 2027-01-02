"""Command line interface."""

import argparse
import sys
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import date

import httpx2
import psycopg

from archaeologist.agent import AgentError, investigate
from archaeologist.answer import answer_question
from archaeologist.claude import ClaudeError
from archaeologist.context import Source
from archaeologist.github import RateLimitError
from archaeologist.index import index
from archaeologist.llm import DEFAULT_MODEL, MODELS
from archaeologist.repositories import choose_repository
from archaeologist.rerank import RerankerError
from archaeologist.run_log import create_log
from archaeologist.saved import Saving
from archaeologist.search import WAYS, Filters, search, search_code
from archaeologist.signals import find_changed_together, find_linked_issues
from archaeologist.summarize import summarize_all
from archaeologist.sync import sync
from archaeologist.team import (
    Request,
    State,
    always_agree,
    continue_investigation,
    create_id,
    find_warning,
    investigate_together,
)
from archaeologist.tracing import start_tracing, stop_tracing


def main() -> None:
    parser = argparse.ArgumentParser(prog="archaeologist")
    commands = parser.add_subparsers(dest="command", required=True)

    command = commands.add_parser("summarize", help="describe what commits changed and why")
    command.add_argument("shas", nargs="+", metavar="sha", help="commit to describe")
    command.add_argument("--repo", default=".", help="path to the git repository")
    command.set_defaults(run=run_summarize)

    command = commands.add_parser("sync", help="save git and GitHub history to the database")
    command.add_argument("repo", help="path to the git repository")
    command.add_argument(
        "--full", action="store_true", help="load all GitHub data again, not only the changes"
    )
    command.set_defaults(run=run_sync)

    command = commands.add_parser("index", help="calculate embeddings for search by meaning")
    command.set_defaults(run=run_index)

    command = commands.add_parser("search", help="find commits and pull requests by meaning")
    command.add_argument("question", help="question in any language, in quotes")
    command.add_argument("--author", help="part of the name: a full name in git, a login on GitHub")
    command.add_argument("--since", type=parse_date, metavar="DATE", help="first day, YYYY-MM-DD")
    command.add_argument("--until", type=parse_date, metavar="DATE", help="last day, YYYY-MM-DD")
    command.add_argument("--file", help="changed file: a name or the end of a path")
    command.add_argument(
        "--code", action="store_true", help="search the current code instead, without filters"
    )
    command.add_argument(
        "--by",
        choices=WAYS,
        default="best",
        help="by meaning, by words, in both ways, or both with the reranker (best, the default)",
    )
    command.add_argument(
        "--repo", metavar="NAME", help="saved repository, such as flask, if there are several"
    )
    command.set_defaults(run=run_search)

    command = commands.add_parser("ask", help="answer a question from the saved history")
    command.add_argument("question", help="question in any language, in quotes")
    command.add_argument(
        "--model",
        choices=MODELS,
        default=DEFAULT_MODEL,
        help="Claude with your subscription (default) or the local model",
    )
    command.add_argument(
        "--repo", metavar="NAME", help="saved repository, such as flask, if there are several"
    )
    command.add_argument(
        "--fresh", action="store_true", help="ask the model again instead of using a saved answer"
    )
    command.set_defaults(run=run_ask)

    command = commands.add_parser(
        "investigate", help="let the model follow git blame, commits, pull requests and issues"
    )
    command.add_argument("question", nargs="?", help="question in any language, in quotes")
    command.add_argument("--repo", default=".", help="path to the git repository")
    command.add_argument(
        "--model",
        choices=MODELS,
        default=DEFAULT_MODEL,
        help="Claude with your subscription (default) or the local model",
    )
    command.add_argument(
        "--team",
        action="store_true",
        help="several agents with a critic instead of one, several times more expensive",
    )
    command.add_argument(
        "--continue",
        dest="saved_id",
        metavar="ID",
        help="continue a stopped investigation of the team, without a question",
    )
    command.add_argument(
        "--yes",
        action="store_true",
        help="let the team search more without asking you, for scripts",
    )
    command.set_defaults(run=run_investigate)

    command = commands.add_parser(
        "signals", help="show issues with most links, or files that change together with a file"
    )
    command.add_argument("--file", help="full path in the repository, such as src/flask/app.py")
    command.add_argument(
        "--repo", metavar="NAME", help="saved repository, such as flask, if there are several"
    )
    command.set_defaults(run=run_signals)

    args = parser.parse_args()
    try:
        args.run(args)
    except psycopg.OperationalError as error:
        sys.exit(f"The database is unavailable: {error}")
    except RerankerError as error:
        sys.exit(
            f"The reranker is unavailable: {error}. "
            "Start it: scripts/start_reranker.sh path/to/model.gguf. "
            "To search without it, use: archaeologist search --by both"
        )
    except (psycopg.errors.UndefinedTable, psycopg.errors.UndefinedColumn):
        sys.exit("The database tables are missing or outdated. Run: alembic upgrade head")


def run_summarize(args: argparse.Namespace) -> None:
    try:
        failed = summarize_all(args.repo, args.shas)
    # The model is unavailable, so every other commit would fail as well.
    except httpx2.HTTPError as error:
        sys.exit(f"The model is unavailable: {error}")
    print(f"Done: {len(args.shas) - len(failed)}, skipped: {len(failed)}")
    if failed:
        sys.exit(1)


def run_sync(args: argparse.Namespace) -> None:
    try:
        sync(args.repo, args.full)
    except (ValueError, RuntimeError) as error:
        sys.exit(str(error))
    except RateLimitError as error:
        sys.exit(
            f"The request limit is used up. {error}. Saved data is kept, run sync again later."
        )
    except httpx2.HTTPStatusError as error:
        hint = ". Check GITHUB_TOKEN" if error.response.status_code == 401 else ""
        sys.exit(f"GitHub refused the request with status {error.response.status_code}{hint}")
    except httpx2.TransportError as error:
        sys.exit(f"GitHub is unavailable: {error}")


def run_index(args: argparse.Namespace) -> None:
    try:
        index()
    except httpx2.HTTPError as error:
        sys.exit(
            f"The embedding model is unavailable: {error}. Saved data is kept, run index again."
        )


def parse_date(text: str) -> date:
    try:
        return date.fromisoformat(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text} is not a date like 2021-12-31") from None


def get_repository(name: str | None) -> str | None:
    try:
        return choose_repository(name)
    except ValueError as error:
        sys.exit(str(error))


def run_search(args: argparse.Namespace) -> None:
    filters = Filters(args.author, args.since, args.until, args.file)
    if args.code:
        if filters != Filters():
            sys.exit("The filters do not work with --code")
        return run_search_code(args.question, args.by, get_repository(args.repo))
    repo = get_repository(args.repo)
    try:
        results = search(args.question, filters, args.by, repo=repo)
    except httpx2.HTTPError as error:
        sys.exit(f"The embedding model is unavailable: {error}")
    if not results and args.by == "words":
        sys.exit("No commits or pull requests have these words and match the filters")
    if not results and filters != Filters():
        sys.exit("No commits or pull requests match the filters")
    if not results:
        sys.exit("There is nothing to search in. Run: archaeologist index")
    for number, result in enumerate(results, start=1):
        print(f"{number:2}. {result.score:.3f}  {result.date:%Y-%m-%d}  {result.title}")
        print(f"    {result.url}")


def run_search_code(question: str, way: str, repo: str | None) -> None:
    try:
        results = search_code(question, way, repo=repo)
    except httpx2.HTTPError as error:
        sys.exit(f"The embedding model is unavailable: {error}")
    if not results and way == "words":
        sys.exit("No code has these words")
    if not results:
        sys.exit("There is no code to search in. Run: archaeologist sync, then archaeologist index")
    for number, result in enumerate(results, start=1):
        lines = f"{result.start_line}-{result.end_line}"
        print(f"{number:2}. {result.score:.3f}  {result.path}, lines {lines}")
        print(f"    {result.signature or 'code outside functions'}")
        print(f"    {result.url}")


@contextmanager
def send_steps() -> Iterator[None]:
    """Send the steps of the work inside "with" to Langfuse, if it is set up."""
    warning = start_tracing()
    if warning:
        print(f"WARNING: {warning}", file=sys.stderr)
    try:
        yield
    finally:
        # A failed investigation is sent too: it is the one that people want to look at.
        stop_tracing()


def run_ask(args: argparse.Namespace) -> None:
    repo = get_repository(args.repo)
    try:
        with send_steps():
            reply = answer_question(args.question, args.model, repo, saving=Saving(args.fresh))
    except ClaudeError as error:
        sys.exit(
            f"Claude is unavailable: {error}. "
            "To use the local model: archaeologist ask --model local"
        )
    except httpx2.HTTPError as error:
        sys.exit(f"The model is unavailable: {error}")
    except (ValueError, RuntimeError) as error:
        sys.exit(f"The model gave no usable answer: {error}")
    if not reply.sources:
        sys.exit("There is nothing to search in. Run: archaeologist index")
    if reply.saved_at:
        print(f"Saved answer from {reply.saved_at:%Y-%m-%d}, to ask the model again: --fresh\n")
    if not reply.statements:
        print("The history that was found does not answer this question.\n\nThe closest sources:")
        print_links(reply.sources)
        return
    for statement in reply.statements:
        print(f"{statement.text} [{statement.source.label}]")
        print(f'  "{statement.quote}"')
        if not statement.quote_found:
            print("  WARNING: this quote is not in the source, do not trust the statement")
        if statement.source.from_anybody:
            print("  NOTE: nobody has accepted this text, anybody could have written it")
    print("\nSources:")
    print_links([statement.source for statement in reply.statements])


def run_investigate(args: argparse.Namespace) -> None:
    if (args.question is None) == (args.saved_id is None):
        sys.exit("Give either a question or --continue with the ID of a stopped investigation")
    decide = always_agree if args.yes else ask_to_search_more
    try:
        with send_steps():
            run_agents(args, decide)
    except ClaudeError as error:
        sys.exit(
            f"Claude is unavailable: {error}. "
            "To use the local model: archaeologist investigate --model local"
        )
    except httpx2.HTTPError as error:
        sys.exit(f"The model is unavailable: {error}")
    except (AgentError, ValueError) as error:
        sys.exit(f"The investigation failed: {error}")
    except EOFError:
        # There is no keyboard, for example in a script. The pause is saved.
        sys.exit("The team waits for your decision. Use --continue with the ID, or add --yes")


def run_agents(args: argparse.Namespace, decide: Callable[[Request], bool]) -> None:
    """Choose between one agent and the team, and show the answer."""
    if args.saved_id:
        show_team_answer(continue_investigation(args.saved_id, decide, create_reporter()))
    elif args.team:
        id_ = create_id()
        print(f"If it stops, run: archaeologist investigate --continue {id_}", file=sys.stderr)
        show_team_answer(
            investigate_together(
                args.question, args.repo, args.model, id_, decide, create_reporter()
            )
        )
    else:
        show_agent_answer(args)


def show_agent_answer(args: argparse.Namespace) -> None:
    log = create_log()
    print(f"Log: {log.path}", file=sys.stderr)
    found = investigate(args.question, args.repo, args.model, log)
    print(found.answer)
    if not found.complete:
        print("\nWARNING: a limit stopped the investigation, the answer can be incomplete")
    print(f"\nTokens: {found.input_tokens} in, {found.output_tokens} out")


def create_reporter() -> Callable[[str], None]:
    """Show the progress apart from the answer, so that the answer can be saved to a file."""
    started = time.monotonic()
    print("Work in progress, the answer comes at the end:", file=sys.stderr)

    def report(line: str) -> None:
        print(f"{time.monotonic() - started:4.0f}s  {line}", file=sys.stderr, flush=True)

    return report


def ask_to_search_more(request: Request) -> bool:
    """Show what is known, so that the person does not decide blindly."""
    print(
        f"\nThe critic asks for one more search.\n\n"
        f"Question: {request['question']}\n\n"
        f"Already found: {request['found']}\n\n"
        f"Missing: {request['missing']}\n\n"
        "With Claude it takes up to a minute and about 45,000 tokens.\n"
        "Search more? [y/N] ",
        end="",
        file=sys.stderr,
        flush=True,
    )
    # Only a clear yes spends the tokens.
    return input().strip().lower() in ("y", "yes")


def show_team_answer(state: State) -> None:
    print(state["answer"])
    warning = find_warning(state)
    if warning:
        print(f"\nWARNING: {warning}")
    print(f"\nTokens: {state['input_tokens']} in, {state['output_tokens']} out")


def run_signals(args: argparse.Namespace) -> None:
    repo = get_repository(args.repo)
    if repo is None:
        sys.exit("There is no saved history. Run: archaeologist sync")
    if args.file is None:
        for issue in find_linked_issues(repo):
            print(f"issue {issue.number}: {issue.title}")
            print(f"    commits: {issue.commits}, pull requests: {issue.pull_requests}")
        return
    found = find_changed_together(repo, args.file)
    if not found:
        sys.exit(f"No files change together with {args.file}. Is it the full path?")
    print(f"{args.file} was changed by {found[0].total} commits, together with:")
    for file in found:
        print(f"{file.share:5.0%}  {file.together:3}  {file.path}")


def print_links(sources: list[Source]) -> None:
    # Several statements can have the same source, a dictionary leaves only one of each.
    for source in {source.label: source for source in sources}.values():
        print(f"- {source.label}: {source.title}\n  {source.url}")
