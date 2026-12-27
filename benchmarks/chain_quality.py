"""Check whether the agent answers better when it can follow the links between records.

Usage: uv run --env-file .env python benchmarks/chain_quality.py path/to/flask path/to/rerunfailures

Every question goes to the agent with the tool follow_links and without it. A correct answer can be
a guess, so the opened records are checked too: "needs" has groups, one record of each is needed.
The replies are kept in files. --runs=2 repeats everything with new replies.
"""

import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from answer_quality import FOLDER, remember, show
from common import PROJECTS
from word_search import load

from archaeologist import agent, judge
from archaeologist.run_log import RunLog

WORKERS = 6
WAYS = ("without", "with")
OPENING = {"get_pr": "number", "get_issue": "number", "get_commit": "sha"}
ask_claude = agent.MODELS["claude"]


def add_way(way: str, run: int) -> str:
    """Register the agent with its own set of tools and its own saved replies as a model."""

    def ask(system: str, user: str, schema: dict, model: str) -> dict:
        started = time.monotonic()
        turn = ask_claude(json.loads(user), schema["tools"])
        return vars(turn) | {"seconds": time.monotonic() - started}

    ask_once = remember(ask)

    def ask_saved(messages: list[dict], tools: list[dict]) -> agent.Turn:
        if way == "without":
            tools = [tool for tool in tools if tool["function"]["name"] != "follow_links"]
        reply = ask_once(f"agent, run {run}", json.dumps(messages), {"tools": tools}, "claude")
        seconds[messages[1]["content"]] = seconds.get(messages[1]["content"], 0) + reply["seconds"]
        return agent.Turn(**{key: reply[key] for key in reply if key != "seconds"})

    seconds = ask_saved.seconds = {}
    name = f"{way}-{run}"
    agent.MODELS[name] = ask_saved
    return name


def get_opened(events: list[dict]) -> list[str]:
    """Return the records whose text the agent has read, not only their titles."""
    return [
        str(event["arguments"][OPENING[event["name"]]])
        for event in events
        if event["event"] == "tool"
        and event["name"] in OPENING
        and not event["result"].startswith(("Error", "There is no"))
    ]


def grade(number: int, question: dict, path: str, name: str) -> dict:
    log = RunLog(FOLDER / "agent_logs" / f"chain-{number}-{name}.jsonl")
    log.path.parent.mkdir(parents=True, exist_ok=True)
    log.path.unlink(missing_ok=True)
    found = agent.investigate(question["russian"], path, name, log)
    events = [json.loads(line) for line in log.path.read_text(encoding="utf-8").splitlines()]
    opened = get_opened(events)
    read = [any(one[:8] in group for one in opened) for group in question["needs"]]
    verdict = judge.judge(question["russian"], question["answer"], True, [found.answer])
    return {
        "way": name.split("-")[0],
        "kind": question["kind"],
        "question": question["russian"],
        "expected": question["answer"],
        "answer": found.answer,
        "steps": [f"{e['name']} {e['arguments']}" for e in events if e["event"] == "tool"],
        "read": f"{sum(read)} of {len(read)}",
        "all_read": all(read),
        "complete": found.complete,
        "requests": sum(event["event"] == "model" for event in events),
        "input_tokens": found.input_tokens,
        "seconds": agent.MODELS[name].seconds[question["russian"]],
        "grade": verdict.grade,
        "reason": verdict.reason,
    }


if __name__ == "__main__":
    paths = [one for one in sys.argv[1:] if not one.startswith("--")]
    repos = dict(zip([project.repo for project in PROJECTS.values()], paths, strict=True))
    runs = next((int(one.split("=")[1]) for one in sys.argv if one.startswith("--runs=")), 1)
    judge.chat = remember(judge.chat)
    questions = load("chain_questions.json")
    names = [add_way(way, run) for run in range(1, runs + 1) for way in WAYS]
    with ThreadPoolExecutor(WORKERS) as pool:
        jobs = [
            pool.submit(grade, number, question, repos[question["repo"]], name)
            for number, question in enumerate(questions, start=1)
            for name in names
        ]
        results = [job.result() for job in jobs]

    for number, question in enumerate(questions, start=1):
        print(f"\n{number}. [{question['kind']}] {question['russian']}")
        for one in results:
            if one["question"] == question["russian"]:
                print(
                    f"   {one['way']:8} {one['grade']:8} read {one['read']}"
                    f"  requests {one['requests']}  {' -> '.join(one['steps'])}"
                )
                if one["grade"] != "correct":
                    print(f"      {one['reason']}")
    for kind in ("chain", "one"):
        print(f"\n{kind}")
        for way in WAYS:
            chosen = [one for one in results if one["kind"] == kind and one["way"] == way]
            show(f"  {way}", chosen)
            print(f"    all records read: {sum(one['all_read'] for one in chosen)}", end="")
            for key in ("requests", "input_tokens", "seconds"):
                print(f", {key} {statistics.mean(one[key] for one in chosen):.1f}", end="")
            print(f", stopped by a limit {sum(not one['complete'] for one in chosen)}")
    file = FOLDER / "chain_quality.json"
    file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nAll the answers and grades: {file}")
