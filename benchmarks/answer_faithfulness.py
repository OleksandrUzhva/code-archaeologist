"""Check whether the sources support every statement in the answers of the ask command.

Usage: uv run --env-file .env python benchmarks/answer_faithfulness.py [claude|local] [project]

First the check itself is tested on control statements whose results are known. The answers are
the same as in answer_quality.py and come from the same files.
"""

import json
import sys
from concurrent.futures import ThreadPoolExecutor

from answer_quality import FOLDER, WORKERS, remember
from common import PROJECTS, Project
from search_metrics import rewrite_all
from word_search import load

from archaeologist import answer, faithfulness
from archaeologist.context import Source, collect


def check_control(control: dict) -> list[dict]:
    label = control["source"].split("]")[0].strip("[")
    source = Source(label, "", "", control["source"])
    texts = [one["text"] for one in control["statements"]]
    statements = [answer.Statement(text, "", source, True) for text in texts]
    checks = faithfulness.check_statements(statements)
    return [
        {"text": one["text"], "expected": one["supported"], **check.model_dump()}
        for one, check in zip(control["statements"], checks, strict=True)
    ]


def check_answer(question: str, queries: list[str], model: str, repo: str) -> list[dict]:
    statements = answer.answer_from(question, collect(question, queries, repo), model)
    checks = faithfulness.check_statements(statements)
    return [
        {
            "question": question,
            "text": statement.text,
            "source": statement.source.label,
            "quote": statement.quote,
            "quote_found": statement.quote_found,
            **check.model_dump(),
        }
        for statement, check in zip(statements, checks, strict=True)
    ]


def check_controls() -> list[dict]:
    with ThreadPoolExecutor(WORKERS) as pool:
        return sum(pool.map(check_control, load("check_controls.json")), [])


def check_all(model: str, project: Project) -> list[list[dict]]:
    """Return the checks of every answer, an empty list for an answer without statements."""
    questions = [question["russian"] for question in load(project.questions)]
    rewritten = rewrite_all(questions, model, project.repo)
    with ThreadPoolExecutor(WORKERS) as pool:
        return list(
            pool.map(lambda q, r: check_answer(q, r, model, project.repo), questions, rewritten)
        )


if __name__ == "__main__":
    model = "local" if "local" in sys.argv else "claude"
    answer.chat, faithfulness.chat = remember(answer.chat), remember(faithfulness.chat)
    name = "rerunfailures" if "rerunfailures" in sys.argv else "flask"
    controls, found = check_controls(), check_all(model, PROJECTS[name])

    right = sum(one["supported"] == one["expected"] for one in controls)
    print(f"Control statements judged correctly: {right} of {len(controls)}")
    for one in controls:
        if one["supported"] != one["expected"]:
            print(f"  {one['text']}\n    supported {one['supported']}: {one['reason']}")

    statements = sum(found, [])
    for number, checks in enumerate(found, start=1):
        for one in checks:
            if not one["supported"] or not one["quote_found"]:
                print(f"\n{number}. {one['question']}\n   [{one['source']}] {one['text']}")
                print(f"   supported {one['supported']}, quote found {one['quote_found']}")
                print(f"   {one['reason']}")
    answers = [checks for checks in found if checks]
    clean = sum(all(one["supported"] for one in checks) for checks in answers)
    print(f"\nStatements supported: {sum(s['supported'] for s in statements)} of {len(statements)}")
    print(f"Quotes found: {sum(s['quote_found'] for s in statements)} of {len(statements)}")
    print(f"Answers with every statement supported: {clean} of {len(answers)}")
    file = FOLDER / f"checked_{name}_{model}.json"
    file.write_text(json.dumps(found, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"All the checks: {file}")
