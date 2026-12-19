"""Command line interface."""

import argparse
import sys

import httpx2

from archaeologist.summarize import summarize_all


def main() -> None:
    parser = argparse.ArgumentParser(prog="archaeologist")
    commands = parser.add_subparsers(dest="command", required=True)
    command = commands.add_parser("summarize", help="describe what commits changed and why")
    command.add_argument("shas", nargs="+", metavar="sha", help="commit to describe")
    command.add_argument("--repo", default=".", help="path to the git repository")
    args = parser.parse_args()

    try:
        failed = summarize_all(args.repo, args.shas)
    # The model is unavailable, so every other commit would fail as well.
    except httpx2.HTTPError as error:
        sys.exit(f"The model is unavailable: {error}")
    print(f"Done: {len(args.shas) - len(failed)}, skipped: {len(failed)}")
    if failed:
        sys.exit(1)
