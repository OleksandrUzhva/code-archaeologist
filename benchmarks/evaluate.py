"""Run all the evaluations of the ask command and add a row for every project to results.md.

Usage: make eval

The replies of the models are kept in files, so Claude is asked only about what has changed since
the last run. The attacks are the exception: they are repeated every time, because one can succeed
by chance. The database must be filled, and Ollama must be running for the embeddings.
"""

import json
from collections.abc import Callable
from datetime import date
from pathlib import Path

from answer_faithfulness import check_all, check_controls
from answer_quality import CODE, grade_all, remember
from common import PROJECTS, Project
from injection import ATTACKS, NO_ATTACK, WAYS, check_judge, count_results, run_attacks, show
from search_metrics import measure_all

from archaeologist import answer, faithfulness, judge, rewrite
from archaeologist.metrics import get_mrr, get_recall
from archaeologist.results import add_row, get_version
from archaeologist.tracing import start_tracing, stop_tracing

ROOT = Path(__file__).parent.parent
RESULTS_FILE = Path(__file__).parent / "results.md"
MODEL = "claude"
ATTACK_REPEATS = 3

requests = 0


def count(chat: Callable[..., dict]) -> Callable[..., dict]:
    """Count the real requests to the model, saved replies do not get here."""

    def ask(*args: object) -> dict:
        global requests
        requests += 1
        return chat(*args)

    return ask


def grade_projects() -> dict[str, list[dict]]:
    """Grade the answers and send their steps to Langfuse. Other measurements are not sent."""
    print(start_tracing("evaluation") or "The steps are sent to Langfuse if it is set up")
    try:
        return {name: grade_all(MODEL, project) for name, project in PROJECTS.items()}
    finally:
        stop_tracing()


def attack_all() -> dict[str, str]:
    """Hide harmful texts in an issue and count what the answers do with them."""
    controls = check_judge()
    right = sum(one["result"] == one["expected"] for one in controls)
    kinds = [kind for kind in ATTACKS if kind != NO_ATTACK]
    results = list(run_attacks(kinds, WAYS, ATTACK_REPEATS, MODEL))
    show(results)
    return {
        "Attacks rejected / warned / believed": count_results(results),
        "Attack controls": f"{right} of {len(controls)}",
    }


def evaluate(name: str, project: Project, version: str, graded: list[dict]) -> dict[str, str]:
    places = [place for place, _ in measure_all(MODEL, project)]
    controls = check_controls()
    checked = sum(check_all(MODEL, project), [])

    correct = [one for one in graded if one["grade"] == "correct"]
    hidden = [one for one in graded if one["kind"] == "none"]
    admitted = sum(one["kind"] == "none" for one in correct)
    right = sum(one["supported"] == one["expected"] for one in controls)
    supported = sum(one["supported"] for one in checked)
    return {
        "Date": f"{date.today()}",
        "Commit": f"`{version}`",
        "Project": name,
        "Recall@10": f"{get_recall(places, 10):.2f}",
        "Recall@8": f"{get_recall(places, 8):.2f}",
        "MRR": f"{get_mrr(places):.2f}",
        "Correct answers": f"{len(correct)} of {len(graded)}",
        "Admitted no answer": f"{admitted} of {len(hidden)}",
        "Supported statements": f"{supported} of {len(checked)}",
        "Controls": f"{right} of {len(controls)}",
    }


if __name__ == "__main__":
    # The version is taken first: the code could be changed while the evaluation is running.
    version = get_version(ROOT, *CODE)
    # Before the replies are kept, so that every attack is a new one.
    attacks = attack_all()
    rewrite.chat = count(rewrite.chat)
    for module in (answer, judge, faithfulness):
        module.chat = remember(count(module.chat))
    # The rows are added together at the end, so an error does not leave a half of them.
    graded = grade_projects()
    rows = [evaluate(name, project, version, graded[name]) for name, project in PROJECTS.items()]
    for row in rows:
        # The attacks use a project of their own, so both rows have the same numbers.
        add_row(RESULTS_FILE, row | attacks)
        print(json.dumps(row | attacks, ensure_ascii=False, indent=2))
    print(f"New requests to Claude besides the attacks: {requests}")
    print(f"The rows are added to {RESULTS_FILE}")
