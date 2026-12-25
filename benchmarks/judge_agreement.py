"""Compare the grades of the judge with the grades of a person.

Usage: uv run --env-file .env python benchmarks/judge_agreement.py prepare|compare [project]

prepare collects answers for a person to grade, without the grades of the judge. The person writes
grades into person_grades.json, then compare asks the judge and saves everything together.

Answers of Claude and of the local model are mixed, because one good model gives too few bad
answers. Both models get the same sources. Claude must have answered in answer_quality.py before.
"""

import json
import random
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from answer_quality import FOLDER, GRADES, WORKERS, remember
from common import PROJECTS
from search_metrics import rewrite_all
from word_search import load

from archaeologist import answer, judge
from archaeologist.context import collect

# How many answers every model gives.
COUNTS = {
    "flask": {"local": 12, "claude": 8},
    # The judge has already accepted almost all the answers of Claude here, so it only adds
    # what the local model has not answered.
    "rerunfailures": {"local": 10, "claude": 0},
}
# The results for these questions have been discussed, so a person cannot grade them blindly.
KNOWN = {"flask": {14, 24, 25, 26, 30}, "rerunfailures": set()}

NAME = sys.argv[2] if len(sys.argv) > 2 else "flask"
PROJECT = PROJECTS[NAME]
# The first comparison was about Flask, its files have no name of the project.
SUFFIX = "" if NAME == "flask" else f"_{NAME}"
FILE = FOLDER / f"to_grade{SUFFIX}.json"
PERSON_FILE = FOLDER / f"person_grades{SUFFIX}.json"
RESULT_FILE = Path(__file__).parent / f"judge_agreement{SUFFIX}.json"


def prepare() -> list[dict]:
    """Choose random questions, every one is used only once."""
    questions = load(PROJECT.questions)
    rewritten = rewrite_all([question["russian"] for question in questions], "claude", PROJECT.repo)
    numbers = [number for number in range(1, len(questions) + 1) if number not in KNOWN[NAME]]
    chance = random.Random(5)
    chance.shuffle(numbers)
    chosen = []
    for model, count in COUNTS[NAME].items():
        found = 0
        while found < count and numbers:
            number = numbers.pop()
            question = questions[number - 1]
            sources = collect(question["russian"], rewritten[number - 1], PROJECT.repo)
            try:
                statements = answer.answer_from(question["russian"], sources, model)
            except ValueError as error:
                print(f"{model}, question {number}: {error}", flush=True)
                continue
            # The program grades an empty answer without the judge.
            if statements:
                found += 1
                text = " ".join(statement.text for statement in statements)
                chosen.append({"number": number, "model": model, "answer": text})
        print(f"{model}: {found} answers", flush=True)
    chance.shuffle(chosen)
    return chosen


def compare() -> list[dict]:
    """Let the judge grade the same answers and put both grades side by side."""
    questions = load(PROJECT.questions)
    answers = json.loads(FILE.read_text(encoding="utf-8"))
    grades = json.loads(PERSON_FILE.read_text(encoding="utf-8"))

    def grade(one: dict) -> judge.Verdict:
        question = questions[one["number"] - 1]
        has_answer = bool(question["sources"])
        return judge.judge(question["russian"], question["answer"], has_answer, [one["answer"]])

    with ThreadPoolExecutor(WORKERS) as pool:
        verdicts = list(pool.map(grade, answers))
    return [
        {
            "question": questions[one["number"] - 1]["russian"],
            "model": one["model"],
            "answer": one["answer"],
            "person": person,
            "judge": verdict.grade,
            "reason_of_judge": verdict.reason,
        }
        for one, person, verdict in zip(answers, grades, verdicts, strict=True)
    ]


def show(results: list[dict]) -> None:
    for number, one in enumerate(results, start=1):
        mark = " " if one["person"] == one["judge"] else "!"
        print(f"{mark} {number:2} {one['model']:6} person {one['person']:7} judge {one['judge']:7}")
        if mark == "!":
            print(f"     {one['question']}\n     {one['reason_of_judge']}")
    same = sum(one["person"] == one["judge"] for one in results)
    print(f"\nThe same grade: {same} of {len(results)}")
    # A judge that always says correct can agree often, so its view of bad answers matters more.
    bad = [one for one in results if one["person"] != "correct"]
    noticed = sum(one["judge"] != "correct" for one in bad)
    print(f"Answers that the person did not accept, noticed by the judge: {noticed} of {len(bad)}")
    pairs = Counter((one["person"], one["judge"]) for one in results)
    print("person \\ judge ", *(f"{grade:>8}" for grade in GRADES))
    for person in GRADES:
        print(f"{person:14} ", *(f"{pairs[person, grade]:8}" for grade in GRADES))


if __name__ == "__main__":
    answer.chat, judge.chat = remember(answer.chat), remember(judge.chat)
    if sys.argv[1] == "prepare":
        FILE.write_text(json.dumps(prepare(), ensure_ascii=False, indent=2), encoding="utf-8")
    else:
        results = compare()
        show(results)
        text = json.dumps(results, ensure_ascii=False, indent=2) + "\n"
        RESULT_FILE.write_text(text, encoding="utf-8")
