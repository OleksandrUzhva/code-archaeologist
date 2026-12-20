"""Command line interface."""

import argparse
import sys

import httpx2
import psycopg

from archaeologist.summarize import summarize_all
from archaeologist.sync import sync


def main() -> None:
    parser = argparse.ArgumentParser(prog="archaeologist")
    commands = parser.add_subparsers(dest="command", required=True)

    command = commands.add_parser("summarize", help="describe what commits changed and why")
    command.add_argument("shas", nargs="+", metavar="sha", help="commit to describe")
    command.add_argument("--repo", default=".", help="path to the git repository")
    command.set_defaults(run=run_summarize)

    command = commands.add_parser("sync", help="save the git history to the database")
    command.add_argument("repo", help="path to the git repository")
    command.set_defaults(run=run_sync)

    args = parser.parse_args()
    args.run(args)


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
        added, known = sync(args.repo)
    except ValueError as error:
        sys.exit(str(error))
    except psycopg.OperationalError as error:
        sys.exit(f"The database is unavailable: {error}")
    except psycopg.errors.UndefinedTable:
        sys.exit("The database has no tables. Create them: alembic upgrade head")
    print(f"Commits added: {added}, already saved: {known}")
