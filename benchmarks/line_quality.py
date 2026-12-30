"""Compare ask and the agent on questions about certain lines of the code.

Usage: uv run --env-file .env python benchmarks/line_quality.py path/to/flask path/to/rerunfailures

Both get the same questions and the same judge. The questions were written after the agent and only
for lines with a clear history, so they show what each command is able to do, not the average.
"""

import json
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import agent_quality
from answer_quality import FOLDER, WORKERS, remember, show
from common import PROJECTS
from word_search import load

from archaeologist import answer, judge, rewrite
from archaeologist.context import collect


def add_time(chat):
    def ask(*args: object) -> dict:
        started = time.monotonic()
        reply = chat(*args)
        return reply | {"seconds": time.monotonic() - started}

    return ask


def grade_ask(question: dict) -> dict:
    """Do the same as the ask command and count what its two requests cost."""
    repo = PROJECTS[question["project"]].repo
    replies = []

    def note(chat):
        def ask(*args: object) -> dict:
            replies.append(chat(*args))
            return replies[-1]

        return ask

    # Every question goes alone, so replacing the functions of the modules is safe here.
    rewrite.chat, answer.chat = note(ask_rewrite), note(ask_answer)
    queries = rewrite.rewrite(question["russian"], "claude", repo)
    sources = collect(question["russian"], queries, repo)
    texts = [one.text for one in answer.answer_from(question["russian"], sources, "claude")]
    verdict = judge.judge(question["russian"], question["answer"], bool(question["sources"]), texts)
    return {
        "question": question["russian"],
        "answer": " ".join(texts) or "—",
        "grade": verdict.grade,
        "reason": verdict.reason,
        "requests": len(replies),
        "input_tokens": sum(reply["input_tokens"] for reply in replies),
        "seconds": sum(reply["seconds"] for reply in replies),
    }


if __name__ == "__main__":
    paths = dict(zip(PROJECTS, sys.argv[1:], strict=True))
    ask_rewrite, ask_answer = remember(add_time(rewrite.chat)), remember(add_time(answer.chat))
    judge.chat = remember(judge.chat)
    questions = load("line_questions.json")
    by_ask = [grade_ask(question) for question in questions]

    agent_quality.remember_turns("claude", "claude")
    with ThreadPoolExecutor(WORKERS) as pool:
        by_agent = list(
            pool.map(lambda q: agent_quality.grade(q, paths[q["project"]], "claude"), questions)
        )
    for number, (first, second) in enumerate(zip(by_ask, by_agent, strict=True), start=1):
        print(f"\n{number}. {first['question']}")
        print(f"   ask, {first['grade']}: {first['answer']}\n      {first['reason']}")
        print(f"   agent, {second['grade']}: {second['answer']}\n      {second['reason']}")
        print(f"      {second.get('steps')}")
    print()
    show("ask", by_ask)
    show("agent", by_agent)
    for key in ("requests", "input_tokens"):
        means = [statistics.mean(one.get(key, 0) for one in both) for both in (by_ask, by_agent)]
        print(f"{key}: ask {means[0]:.1f}, agent {means[1]:.1f} per question")
    ask_seconds = statistics.mean(one["seconds"] for one in by_ask)
    agent_seconds = sum(agent_quality.agent.MODELS["claude"].seconds.values()) / len(questions)
    print(f"seconds of the model: ask {ask_seconds:.1f}, agent {agent_seconds:.1f} per question")
    file = FOLDER / "line_quality.json"
    text = json.dumps({"ask": by_ask, "agent": by_agent}, ensure_ascii=False, indent=2)
    file.write_text(text, encoding="utf-8")
