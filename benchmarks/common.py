"""Questions and measurements shared by the benchmarks."""

import statistics
import time
from collections.abc import Callable
from dataclasses import dataclass

from archaeologist.embed import QUESTION_TASK, embed

LIMIT = 10
# The older questions are about this project, other saved ones must not get into the results.
REPO = "pallets/flask"


@dataclass(frozen=True)
class Project:
    """A saved repository with the questions about it."""

    repo: str
    questions: str


FLASK = Project(REPO, "answer_questions.json")
# A small project that a model knows worse. Most of the questions are about changes made in 2026.
RERUNFAILURES = Project("pytest-dev/pytest-rerunfailures", "answer_questions_rerunfailures.json")
PROJECTS = {"flask": FLASK, "rerunfailures": RERUNFAILURES}

# Russian questions check that the search works across languages.
QUESTIONS = [
    "почему убрали поддержку старых версий Python?",
    "где ускорили работу приложения?",
    "почему перестали использовать Travis?",
    "зачем нужен _tojson_filter?",
    "что изменили в обработке ошибок?",
    "когда добавили поддержку async?",
    "почему изменили работу сессий?",
    "как исправили утечку памяти?",
    "зачем добавили blueprints?",
    "почему удалили flask.ext?",
    "что исправили в загрузке конфигурации?",
    "why was the application context changed?",
    "how are static files served?",
    "why was the JSON provider added?",
    "what was fixed in the test client?",
    "why did they move to the src layout?",
    "security fix for cookies",
    "why was before_first_request removed?",
    "what changed in the command line interface?",
    "why pin the dependencies?",
]

Distances = list[float]


def embed_questions() -> list[list[float]]:
    return embed([f"Instruct: {QUESTION_TASK}\nQuery:{question}" for question in QUESTIONS])


def measure(
    ask: Callable[[list[float]], Distances], vectors: list[list[float]]
) -> tuple[list[Distances], float]:
    """Ask every question once, return the distances and the median time in milliseconds."""
    ask(vectors[0])  # warm up: the data gets into memory
    answers, times = [], []
    for vector in vectors:
        start = time.perf_counter()
        answers.append(ask(vector))
        times.append(1000 * (time.perf_counter() - start))
    return answers, statistics.median(times)


def get_recall(exact: list[Distances], found: list[Distances]) -> float:
    """Return the share of the exact answers that were found.

    Distances are compared instead of ids, because equal texts have equal distances.
    """
    good = sum(
        sum(distance <= right[-1] + 1e-4 for distance in answer)
        for right, answer in zip(exact, found, strict=True)
    )
    return good / sum(len(right) for right in exact)


def report(name: str, exact: list[Distances], result: tuple[list[Distances], float]) -> None:
    answers, ms = result
    count = statistics.mean(len(answer) for answer in answers)
    recall = get_recall(exact, answers)
    print(f"{name:42} {ms:6.1f} ms  {count:4.1f} results  recall {recall:.3f}", flush=True)
