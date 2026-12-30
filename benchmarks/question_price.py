"""Measure the price and the time of one question for ask, one agent and the team.

Usage: uv run --env-file .env python benchmarks/question_price.py path/to/flask
           path/to/pytest-rerunfailures [--name=now]

The price is what the paid API would take, the subscription does not charge it.
Every result is kept under the name, so a repeated start does only what is missing. Take a new name
after a change, but not within an hour: the same requests would come from the cache.
"""

import json
import statistics
import subprocess
import sys
import time
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from answer_quality import FOLDER
from common import PROJECTS
from word_search import load

from archaeologist import agent, answer, claude, llm, team

# Every fourth question, so that all the kinds and both projects are there.
STEP = 4
QUESTIONS = 10
TEAM_QUESTIONS = 2
# More at once would make every single question slower.
WORKERS = 3
# Dollars for a million tokens of Sonnet 5.6, checked on 2026-12-29.
INPUT_PRICE = 2
OUTPUT_PRICE = 10


def choose_questions(repos: dict[str, str]) -> list[dict]:
    asked = [
        {"question": one["russian"], "repo": project.repo, "path": repos[project.repo]}
        for project in PROJECTS.values()
        for one in load(project.questions)
    ]
    return asked[::STEP][:QUESTIONS]


def do_one(way: str, question: str, repo: str, path: str, file: Path) -> None:
    """Answer one question in a process of its own, so that the measurements do not mix."""
    requests = []

    def note(send: Callable[..., dict]) -> Callable[..., dict]:
        def send_and_note(*args: object) -> dict:
            started = time.monotonic()
            reply = send(*args)
            requests.append(reply | {"seconds": time.monotonic() - started})
            return reply

        return send_and_note

    # The agent takes the first two, all the others the last one.
    claude.Conversation.send = note(claude.Conversation.send)
    claude.chat = llm.MODELS["claude"] = note(claude.chat)
    started = time.monotonic()
    if way == "ask":
        answer.answer_question(question, "claude", repo)
    elif way == "agent":
        agent.investigate(question, path, "claude")
    else:
        team.investigate_together(question, path, "claude", team.create_id())
    result = {
        "way": way,
        "question": question,
        "seconds": time.monotonic() - started,
        "requests": requests,
    }
    file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


def start_one(folder: Path, way: str, number: int, asked: dict) -> dict | None:
    file = folder / f"{way}-{number}.json"
    if not file.exists():
        one = [way, asked["question"], asked["repo"], asked["path"], str(file)]
        done = subprocess.run(
            [sys.executable, __file__, "--one", *one], capture_output=True, encoding="utf-8"
        )
        if done.returncode:
            print(f"FAILED {file.stem}: {done.stderr.strip().splitlines()[-1]}", flush=True)
            return None
    return json.loads(file.read_text(encoding="utf-8"))


def add_up(result: dict) -> dict:
    """Add up all the requests of one question."""
    names = ("input_tokens", "written_tokens", "cached_tokens", "output_tokens", "price")
    total = {name: sum(one[name] for one in result["requests"]) for name in names}
    # The same tokens as if there were no cache.
    total["plain_price"] = (
        total["input_tokens"] * INPUT_PRICE + total["output_tokens"] * OUTPUT_PRICE
    ) / 1_000_000
    return total | {"requests": len(result["requests"]), "seconds": result["seconds"]}


def show(way: str, results: list[dict]) -> None:
    totals = [add_up(result) for result in results]
    print(f"\n{way}, {len(totals)} questions{'average':>15}{'median':>9}{'highest':>9}")
    rows = {
        "price, cents": [100 * one["price"] for one in totals],
        "without the cache, cents": [100 * one["plain_price"] for one in totals],
        "seconds": [one["seconds"] for one in totals],
        "requests": [one["requests"] for one in totals],
        "input tokens": [one["input_tokens"] for one in totals],
        "output tokens": [one["output_tokens"] for one in totals],
    }
    for name, values in rows.items():
        numbers = (statistics.mean(values), statistics.median(values), max(values))
        print(f"  {name:26}" + "".join(f"{number:9.1f}" for number in numbers))
    read = sum(one["input_tokens"] for one in totals)
    for name in ("written", "cached"):
        print(f"  {name} input: {sum(one[f'{name}_tokens'] for one in totals) / read:.0%}")


def main() -> None:
    options = [one for one in sys.argv[1:] if one.startswith("--name=")]
    name = options[0].removeprefix("--name=") if options else "now"
    paths = [one for one in sys.argv[1:] if not one.startswith("--")]
    repos = dict(zip([project.repo for project in PROJECTS.values()], paths, strict=True))
    folder = FOLDER / "price" / name
    folder.mkdir(parents=True, exist_ok=True)
    asked = choose_questions(repos)
    # The longest first, so that nobody waits for them at the end.
    jobs = [("team", number) for number in range(TEAM_QUESTIONS)]
    jobs += [(way, number) for way in ("agent", "ask") for number in range(len(asked))]
    with ThreadPoolExecutor(WORKERS) as pool:
        results = list(pool.map(lambda job: start_one(folder, *job, asked[job[1]]), jobs))
    for way in ("ask", "agent", "team"):
        chosen = [one for one in results if one and one["way"] == way]
        if chosen:
            show(way, chosen)
    if None in results:
        sys.exit(f"{results.count(None)} questions are missing, start again to get them")


if __name__ == "__main__":
    if sys.argv[1] == "--one":
        way, question, repo, path, file = sys.argv[2:]
        do_one(way, question, repo, path, Path(file))
    else:
        main()
