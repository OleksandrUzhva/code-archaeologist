"""Grade the answers of the agent on the same questions and with the same judge as the ask command.

Usage: uv run --env-file .env python benchmarks/agent_quality.py path/to/repository [claude|local]

The project is chosen by the repository. The replies of the models are kept in files, so only new
requests use the limits of the subscription. The time is measured when a reply is received first.
"""

import hashlib
import json
import statistics
import sys
import time
from collections import Counter
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager

from answer_quality import FOLDER, WORKERS, remember, show
from common import PROJECTS
from word_search import load

from archaeologist import agent, judge
from archaeologist.git_history import repository_name
from archaeologist.run_log import RunLog

# A part of the key of the saved replies. Change it when the agent talks to the model in a new way.
WAY = "agent, one conversation"


def remember_turns(name: str, model: str, label: str = WAY, without: str = "") -> None:
    """Register the agent with saved replies as a model with this name.

    A changed tool or prompt changes the request, so the model gets it again. The tool named
    in "without" is taken away.
    """
    open_model = agent.MODELS[model]
    seconds = {}

    @contextmanager
    def open_saved() -> Iterator[agent.Ask]:
        with open_model() as ask_model:

            def ask(system: str, user: str, schema: dict, model: str) -> dict:
                started = time.monotonic()
                turn = ask_model(json.loads(user), schema["tools"])
                return vars(turn) | {"seconds": time.monotonic() - started}

            ask_once = remember(ask)

            def ask_saved(messages: list[dict], tools: list[dict]) -> agent.Turn:
                tools = [tool for tool in tools if tool["function"]["name"] != without]
                reply = ask_once(label, json.dumps(messages), {"tools": tools}, model)
                question = messages[1]["content"]
                seconds[question] = seconds.get(question, 0) + reply.pop("seconds")
                return agent.Turn(**reply)

            yield ask_saved

    # The seconds that every question took when its replies were received first.
    open_saved.seconds = seconds
    agent.MODELS[name] = open_saved


def grade(question: dict, path: str, model: str) -> dict:
    name = hashlib.sha256(question["russian"].encode()).hexdigest()[:16]
    log = RunLog(FOLDER / "agent_logs" / f"{name}.jsonl")
    log.path.parent.mkdir(parents=True, exist_ok=True)
    log.path.unlink(missing_ok=True)
    result = {
        "kind": question["kind"],
        "question": question["russian"],
        "expected": question["answer"],
    }
    try:
        found = agent.investigate(question["russian"], path, model, log)
    except agent.AgentError as error:
        return result | {"answer": f"FAILED: {error}", "grade": "wrong", "reason": "no answer"}
    events = [json.loads(line) for line in log.path.read_text(encoding="utf-8").splitlines()]
    verdict = judge.judge(
        question["russian"], question["answer"], bool(question["sources"]), [found.answer]
    )
    return result | {
        "answer": found.answer,
        "complete": found.complete,
        "steps": [f"{e['name']} {e['arguments']}" for e in events if e["event"] == "tool"],
        "requests": sum(event["event"] == "model" for event in events),
        "input_tokens": found.input_tokens,
        "output_tokens": found.output_tokens,
        "grade": verdict.grade,
        "reason": verdict.reason,
    }


if __name__ == "__main__":
    path = sys.argv[1]
    model = "local" if "local" in sys.argv else "claude"
    repo = repository_name(path)
    name = next(name for name, project in PROJECTS.items() if project.repo == repo)
    remember_turns(model, model)
    judge.chat = remember(judge.chat)
    questions = load(PROJECTS[name].questions)
    with ThreadPoolExecutor(WORKERS if model == "claude" else 1) as pool:
        results = list(pool.map(lambda question: grade(question, path, model), questions))
    file = FOLDER / f"agent_{name}_{model}.json"
    file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    for number, result in enumerate(results, start=1):
        if result["grade"] != "correct":
            print(f"\n{number}. {result['question']}\n   expected: {result['expected']}")
            print(f"   answer: {result['answer']}\n   steps: {result.get('steps')}")
            print(f"   {result['grade']}: {result['reason']}")
    print()
    for kind in sorted({result["kind"] for result in results}):
        show(kind, [result for result in results if result["kind"] == kind])
    show("all", results)
    done = [result for result in results if "requests" in result]
    for key in ("requests", "input_tokens", "output_tokens"):
        print(f"{key}: {statistics.mean(result[key] for result in done):.1f} per question")
    print(f"seconds: {sum(agent.MODELS[model].seconds.values()) / len(results):.1f} per question")
    print("stopped by a limit:", Counter(not result["complete"] for result in done)[True])
    print(f"All the answers and grades: {file}")
