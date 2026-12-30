"""Compare which model of Claude should rewrite the question and which one should answer it.

Usage: uv run --env-file .env python benchmarks/model_choice.py

The judge is always the same strong model, otherwise the check would change with the answers.
Every reply is kept in a file, so a repeated start costs nothing.
"""

import json
import statistics
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial

from answer_quality import FOLDER, remember, show
from common import PROJECTS, Project
from question_price import INPUT_PRICE, OUTPUT_PRICE
from word_search import load

from archaeologist import answer, claude, judge, llm, rewrite
from archaeologist.context import collect

# The commands use only the strong model, the small one is about twenty times cheaper.
llm.MODELS["haiku"] = partial(claude.chat, model="haiku")
llm.MODEL_NAMES["haiku"] = "haiku"

# Who rewrites the question and who answers it.
WAYS = [("claude", "claude"), ("haiku", "claude"), ("claude", "haiku"), ("haiku", "haiku")]
WORKERS = 8

# Every question is answered in a thread of its own, which adds up its price here.
current = threading.local()


def get_price(reply: dict) -> float:
    """Return the price in cents. Replies that were saved earlier have only the tokens."""
    if "price" in reply:
        return 100 * reply["price"]
    tokens = reply["input_tokens"] * INPUT_PRICE + reply["output_tokens"] * OUTPUT_PRICE
    return tokens / 10_000


def add_price(chat: Callable[..., dict]) -> Callable[..., dict]:
    def ask(*args: object) -> dict:
        reply = chat(*args)
        current.price += get_price(reply)
        return reply

    return ask


def grade(way: tuple[str, str], project: Project, question: dict) -> dict:
    current.price = 0
    text, expected, right = question["russian"], question["answer"], question["sources"]
    result = {"way": way, "kind": question["kind"], "question": text, "expected": expected}
    sources = collect(text, rewrite.rewrite(text, way[0], project.repo), project.repo)
    result["given"] = any(source.label.split()[-1] in right for source in sources)
    try:
        statements = answer.answer_from(text, sources, way[1])
    except ValueError as error:
        reason = f"FAILED: {error}"
        return result | {"grade": "wrong", "reason": reason, "price": current.price, "quotes": []}
    price = current.price
    verdict = judge.judge(text, expected, bool(right), [one.text for one in statements])
    return result | {
        "answer": " ".join(one.text for one in statements),
        "quotes": [one.quote_found for one in statements],
        "grade": verdict.grade,
        "reason": verdict.reason,
        "price": price,
    }


def main() -> None:
    rewrite.chat = add_price(remember(rewrite.chat))
    answer.chat = add_price(remember(answer.chat))
    judge.chat = remember(judge.chat)
    jobs = [
        (way, project, question)
        for way in WAYS
        for project in PROJECTS.values()
        for question in load(project.questions)
    ]
    with ThreadPoolExecutor(WORKERS) as pool:
        results = list(pool.map(lambda job: grade(*job), jobs))
    file = FOLDER / "model_choice.json"
    file.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    for way in WAYS:
        chosen = [one for one in results if one["way"] == way]
        print(f"\nrewrites: {way[0]}, answers: {way[1]}")
        for kind in ("names", "plain", "none"):
            show(kind, [one for one in chosen if one["kind"] == kind])
        show("all", chosen)
        known = [one["given"] for one in chosen if one["kind"] != "none"]
        quotes = sum((one["quotes"] for one in chosen), [])
        print(f"the model got a right record: {sum(known)} of {len(known)}")
        print(f"real quotes: {sum(quotes)} of {len(quotes)}")
        print(f"price: {statistics.mean(one['price'] for one in chosen):.2f} cents")
        for one in chosen:
            if one["grade"] != "correct":
                print(f"   {one['grade']} (got a right record: {one['given']}) {one['question']}")
    print(f"\nAll the answers and grades: {file}")


if __name__ == "__main__":
    main()
