"""Let a model grade the answers of the ask command.

Usage: uv run --env-file .env python benchmarks/answer_quality.py [claude|local] [project]

claude or local writes the answers, the judge is always Claude. The replies of the models are kept
in files, so only new requests use the limits of the subscription.
"""

import hashlib
import json
import sys
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from common import PROJECTS, Project
from search_metrics import rewrite_all
from word_search import load

from archaeologist import answer, judge
from archaeologist.context import collect

FOLDER = Path(__file__).parent / ".cache"
WORKERS = 4
GRADES = ("correct", "partly", "wrong")


def remember(chat: Callable[..., dict]) -> Callable[..., dict]:
    """Keep every reply in a file. Any change of the request, such as the prompt, asks again."""

    def ask_once(system: str, user: str, schema: dict, model: str) -> dict:
        request = json.dumps([system, user, schema, model], sort_keys=True)
        file = FOLDER / "replies" / f"{hashlib.sha256(request.encode()).hexdigest()}.json"
        if file.exists():
            return json.loads(file.read_text(encoding="utf-8"))
        reply = chat(system, user, schema, model)
        file.parent.mkdir(parents=True, exist_ok=True)
        file.write_text(json.dumps(reply, ensure_ascii=False), encoding="utf-8")
        return reply

    return ask_once


def grade(question: dict, queries: list[str], model: str, repo: str) -> dict:
    sources = collect(question["russian"], queries, repo)
    statements = answer.answer_from(question["russian"], sources, model)
    texts = [statement.text for statement in statements]
    verdict = judge.judge(question["russian"], question["answer"], bool(question["sources"]), texts)
    return {
        "kind": question["kind"],
        "question": question["russian"],
        "expected": question["answer"],
        "answer": " ".join(texts) or "—",
        "sources": [statement.source.label for statement in statements],
        "grade": verdict.grade,
        "reason": verdict.reason,
    }


def grade_all(model: str, project: Project) -> list[dict]:
    questions = load(project.questions)
    rewritten = rewrite_all([question["russian"] for question in questions], model, project.repo)
    with ThreadPoolExecutor(WORKERS) as pool:
        return list(pool.map(lambda q, r: grade(q, r, model, project.repo), questions, rewritten))


def show(name: str, results: list[dict]) -> None:
    counts = Counter(result["grade"] for result in results)
    print(f"{name:8}", "  ".join(f"{one} {counts[one]:2}" for one in GRADES), f" of {len(results)}")


if __name__ == "__main__":
    model = "local" if "local" in sys.argv else "claude"
    answer.chat, judge.chat = remember(answer.chat), remember(judge.chat)
    name = "rerunfailures" if "rerunfailures" in sys.argv else "flask"
    results = grade_all(model, PROJECTS[name])
    file = FOLDER / f"graded_{name}_{model}.json"
    file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    for number, result in enumerate(results, start=1):
        if result["grade"] != "correct":
            print(f"\n{number}. {result['question']}\n   expected: {result['expected']}")
            print(f"   answer {result['sources']}: {result['answer']}")
            print(f"   {result['grade']}: {result['reason']}")
    print()
    for kind in ("names", "plain", "none"):
        show(kind, [result for result in results if result["kind"] == kind])
    show("all", results)
    print(f"All the answers and grades: {file}")
