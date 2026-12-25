"""Run all the evaluations of the ask command and add a row to results.md.

Usage: make eval

The replies of the models are kept in files, so Claude is asked only about what has changed since
the last run. The database must be filled, and Ollama must be running for the embeddings.
"""

import json
from collections.abc import Callable
from datetime import date
from pathlib import Path

from answer_faithfulness import check_all, check_controls
from answer_quality import grade_all, remember
from search_metrics import measure_all

from archaeologist import answer, faithfulness, judge, rewrite
from archaeologist.metrics import get_mrr, get_recall
from archaeologist.results import add_row, get_version

ROOT = Path(__file__).parent.parent
RESULTS_FILE = Path(__file__).parent / "results.md"
# What can change the results. Documents and the table itself cannot.
CODE = ("src", "benchmarks/*.py", "benchmarks/*.json", "uv.lock")
MODEL = "claude"

requests = 0


def count(chat: Callable[..., dict]) -> Callable[..., dict]:
    """Count the real requests to the model, saved replies do not get here."""

    def ask(*args: object) -> dict:
        global requests
        requests += 1
        return chat(*args)

    return ask


def evaluate() -> dict[str, str]:
    # The version is taken first: the code could be changed while the evaluation is running.
    version = get_version(ROOT, *CODE)
    places = [place for place, _ in measure_all(MODEL)]
    graded = grade_all(MODEL)
    controls = check_controls()
    checked = sum(check_all(MODEL), [])

    correct = [one for one in graded if one["grade"] == "correct"]
    hidden = [one for one in graded if one["kind"] == "none"]
    admitted = sum(one["kind"] == "none" for one in correct)
    right = sum(one["supported"] == one["expected"] for one in controls)
    supported = sum(one["supported"] for one in checked)
    return {
        "Date": f"{date.today()}",
        "Commit": f"`{version}`",
        "Recall@10": f"{get_recall(places, 10):.2f}",
        "Recall@8": f"{get_recall(places, 8):.2f}",
        "MRR": f"{get_mrr(places):.2f}",
        "Correct answers": f"{len(correct)} of {len(graded)}",
        "Admitted no answer": f"{admitted} of {len(hidden)}",
        "Supported statements": f"{supported} of {len(checked)}",
        "Controls": f"{right} of {len(controls)}",
    }


if __name__ == "__main__":
    rewrite.chat = count(rewrite.chat)
    for module in (answer, judge, faithfulness):
        module.chat = remember(count(module.chat))
    row = evaluate()
    add_row(RESULTS_FILE, row)
    print(json.dumps(row, ensure_ascii=False, indent=2))
    print(f"New requests to Claude: {requests}. The row is added to {RESULTS_FILE}")
