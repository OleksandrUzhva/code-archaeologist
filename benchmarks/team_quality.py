"""Compare ask, one agent and the team of agents on the same questions.

Usage: uv run --env-file .env python benchmarks/team_quality.py path/to/flask path/to/rerunfailures
           [--questions=story_questions.json] [--runs=1]

All of them get the same judge. A correct answer can be a guess, so the records that the model has
read are checked too: "needs" has groups, one record of each is needed.
Every answer is kept in a file, so a repeated start does only what is missing. A team that was
stopped continues from its saved state. To measure again after a change, delete the folder "team".
"""

import json
import statistics
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from answer_quality import FOLDER, show
from chain_quality import get_opened
from common import PROJECTS
from word_search import load

from archaeologist import agent, answer, judge, rewrite, team
from archaeologist.context import collect

WAYS = ("ask", "agent", "team")
# The team starts two investigators at once, more questions together would change the time.
WORKERS = 4
RESULTS = FOLDER / "team"


class Events:
    """Takes the place of a log and keeps the events in memory."""

    def __init__(self) -> None:
        self.events = []

    def write(self, event: str, **details: object) -> None:
        self.events.append({"event": event} | details)

    def count_requests(self) -> int:
        return sum(one["event"] == "model" for one in self.events)


def note_replies(chat, replies: list[dict]):
    def ask(*args: object) -> dict:
        replies.append(chat(*args))
        return replies[-1]

    return ask


def run_ask(question: str, path: str, repo: str, file: Path) -> dict:
    replies = []
    rewrite.chat = note_replies(rewrite.chat, replies)
    answer.chat = note_replies(answer.chat, replies)
    sources = collect(question, rewrite.rewrite(question, "claude", repo), repo)
    statements = answer.answer_from(question, sources, "claude")
    return {
        "answer": " ".join(one.text for one in statements),
        "opened": [source.label.split()[-1] for source in sources],
        "requests": len(replies),
        "input_tokens": sum(reply["input_tokens"] for reply in replies),
        "output_tokens": sum(reply["output_tokens"] for reply in replies),
    }


def run_agent(question: str, path: str, repo: str, file: Path) -> dict:
    log = Events()
    found = agent.investigate(question, path, "claude", log)
    return {
        "answer": found.answer,
        "opened": get_opened(log.events),
        "requests": log.count_requests(),
        "input_tokens": found.input_tokens,
        "output_tokens": found.output_tokens,
        "complete": found.complete,
    }


def run_team(question: str, path: str, repo: str, file: Path) -> dict:
    log, replies = Events(), []
    team.chat = note_replies(team.chat, replies)
    team.StepReporter.write = lambda self, event, **details: log.write(event, **details)
    saved = file.with_suffix(".id")
    if saved.exists():
        state = team.continue_investigation(saved.read_text())
    else:
        id_ = team.create_id()
        saved.write_text(id_)
        state = team.investigate_together(question, path, "claude", id_)
    result = {
        "answer": state["answer"],
        "opened": get_opened(log.events),
        "requests": log.count_requests() + len(replies),
        "input_tokens": state["input_tokens"],
        "output_tokens": state["output_tokens"],
        "tasks": state["tasks"],
        "returns": state.get("returns", 0),
        "warning": team.find_warning(state),
        # The time and the opened records of a continued team are only those of the last part.
        "continued": not log.events or len(state["findings"]) < len(state["tasks"]),
    }
    saved.unlink()
    return result


def do_one(way: str, number: int, questions: str, path: str, file: Path) -> None:
    """Answer one question in a process of its own, so that the measurements do not mix."""
    question = load(questions)[number]
    run = {"ask": run_ask, "agent": run_agent, "team": run_team}[way]
    started = time.monotonic()
    result = run(question["russian"], path, question["repo"], file)
    result["seconds"] = time.monotonic() - started
    verdict = judge.judge(
        question["russian"],
        question["answer"],
        True,
        [result["answer"]] if result["answer"] else [],
    )
    read = [any(one[:8] in group for one in result["opened"]) for group in question["needs"]]
    result |= {
        "way": way,
        "question": question["russian"],
        "expected": question["answer"],
        "read": read,
        "grade": verdict.grade,
        "reason": verdict.reason,
    }
    file.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")


def start_one(way: str, number: int, questions: str, path: str, run: int) -> dict | None:
    file = RESULTS / f"{Path(questions).stem}-{number + 1}-{way}-{run}.json"
    if not file.exists():
        one = [way, str(number), questions, path, str(file)]
        done = subprocess.run(
            [sys.executable, __file__, "--one", *one], capture_output=True, encoding="utf-8"
        )
        if done.returncode:
            print(f"FAILED {file.stem}: {done.stderr.strip().splitlines()[-1]}", flush=True)
            return None
        print(f"done {file.stem}", flush=True)
    return json.loads(file.read_text(encoding="utf-8"))


def get_option(name: str, default: str) -> str:
    start = f"--{name}="
    return next((one[len(start) :] for one in sys.argv if one.startswith(start)), default)


def main() -> None:
    paths = [one for one in sys.argv[1:] if not one.startswith("--")]
    repos = dict(zip([project.repo for project in PROJECTS.values()], paths, strict=True))
    questions = get_option("questions", "story_questions.json")
    runs = int(get_option("runs", "1"))
    RESULTS.mkdir(parents=True, exist_ok=True)
    asked = load(questions)
    with ThreadPoolExecutor(WORKERS) as pool:
        # The longest first, so that nobody waits for them at the end.
        jobs = [
            pool.submit(start_one, way, number, questions, repos[question["repo"]], run)
            for run in range(1, runs + 1)
            for way in reversed(WAYS)
            for number, question in enumerate(asked)
        ]
        results = [job.result() for job in jobs]
    results = [result for result in results if result]

    for number, question in enumerate(asked, start=1):
        print(f"\n{number}. {question['russian']}")
        for one in results:
            if one["question"] == question["russian"]:
                read = f"{sum(one['read'])} of {len(one['read'])}"
                print(
                    f"   {one['way']:6}{one['grade']:8} read {read}"
                    f"  requests {one['requests']:2}  tokens {one['input_tokens']:6}"
                    f"  {one['seconds']:4.0f} s"
                    + (f"  returns {one['returns']}" if "returns" in one else "")
                )
                if one["grade"] != "correct":
                    print(f"      {one['reason']}")
    print()
    for way in WAYS:
        chosen = [one for one in results if one["way"] == way]
        if not chosen:
            continue
        show(way, chosen)
        read, needed = (sum(count(one["read"]) for one in chosen) for count in (sum, len))
        print(f"    needed records read: {read} of {needed}", end="")
        for key in ("requests", "input_tokens", "output_tokens", "seconds"):
            print(f", {key} {statistics.mean(one[key] for one in chosen):.0f}", end="")
        print(f", characters {statistics.mean(len(one['answer']) for one in chosen):.0f}")
    if len(results) < len(jobs):
        sys.exit(f"{len(jobs) - len(results)} answers are missing, start again to get them")


if __name__ == "__main__":
    if sys.argv[1] == "--one":
        way, number, questions, path, file = sys.argv[2:]
        do_one(way, int(number), questions, path, Path(file))
    else:
        main()
