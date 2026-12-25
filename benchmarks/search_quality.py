"""Compare embedding models: for how many questions the right record is among the ten closest.

The database is only read. Embeddings of the other model are kept in a file.
"""

import json
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from archaeologist import db
from archaeologist.ask import send
from archaeologist.embed import MODEL, QUESTION_TASK, URL
from archaeologist.index import MAX_CHARS
from archaeologist.search import LIMIT, MERGE_MESSAGE

FOLDER = Path(__file__).parent
BATCH_SIZE = 32

READ = """
    SELECT left(sha, 8), message, embedding::text FROM commits WHERE embedding IS NOT NULL
      AND repo_id = (SELECT id FROM repositories WHERE name = 'pallets/flask')
    UNION ALL
    SELECT number::text, concat_ws(E'\\n\\n', title, body), embedding::text
    FROM pull_requests WHERE embedding IS NOT NULL
      AND repo_id = (SELECT id FROM repositories WHERE name = 'pallets/flask')
"""


@dataclass
class Model:
    """A model with the instructions that its authors recommend."""

    name: str
    question: str
    text: str = ""


GENERAL = Model(MODEL, question=f"Instruct: {QUESTION_TASK}\nQuery:")
CODE = Model(
    "jina-code-embeddings:0.5b",
    question="Find the most relevant answer given the following question:\n",
    text="Candidate answer:\n",
)


def embed(model: Model, texts: list[str]) -> np.ndarray:
    data = send({"model": model.name, "input": texts}, timeout=300, url=URL)
    vectors = np.array(data["embeddings"], dtype=np.float32)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def embed_all(model: Model, texts: list[str]) -> np.ndarray:
    """Calculate the embeddings of all texts, or read them from the file of an earlier run."""
    path = FOLDER / ".cache" / (re.sub(r"\W+", "-", model.name) + ".npy")
    if path.exists():
        vectors = np.load(path)
        if len(vectors) == len(texts):
            return vectors
    path.parent.mkdir(exist_ok=True)
    start = time.perf_counter()
    parts = []
    for first in range(0, len(texts), BATCH_SIZE):
        batch = [model.text + text for text in texts[first : first + BATCH_SIZE]]
        parts.append(embed(model, batch))
        if first % (BATCH_SIZE * 20) == 0:
            print(f"  {first} of {len(texts)}, {time.perf_counter() - start:.0f} s", flush=True)
    vectors = np.concatenate(parts)
    np.save(path, vectors)
    print(f"  {len(texts)} embeddings in {(time.perf_counter() - start) / 60:.1f} min")
    return vectors


def find_places(
    ids: list[str], vectors: np.ndarray, questions: np.ndarray, answers: list[set[str]]
) -> list[int]:
    """Return the place of the first right record for every question."""
    places = []
    for question, right in zip(questions, answers, strict=True):
        order = np.argsort(-(vectors @ question))
        places.append(next(place for place, i in enumerate(order, 1) if ids[i] in right))
    return places


def main() -> None:
    cases = json.loads((FOLDER / "search_questions.json").read_text(encoding="utf-8"))
    answers = [set(case["answers"]) for case in cases]
    with db.connect() as conn:
        rows = [row for row in conn.execute(READ) if not re.match(MERGE_MESSAGE, row[1])]
    ids = [row[0] for row in rows]
    texts = [row[1][:MAX_CHARS] for row in rows]
    print(f"{len(rows)} records without merge commits")

    # The search uses this model, so its embeddings are already in the database.
    saved = np.array([json.loads(row[2]) for row in rows], dtype=np.float32)
    saved /= np.linalg.norm(saved, axis=1, keepdims=True)
    vectors: dict[str, Callable[[], np.ndarray]] = {
        "general": lambda: saved,
        "code": lambda: embed_all(CODE, texts),
    }

    results = {}
    for name, model in (("general", GENERAL), ("code", CODE)):
        table = vectors[name]()
        for language in ("russian", "english"):
            questions = embed(model, [model.question + case[language] for case in cases])
            results[f"{name}, {language}"] = find_places(ids, table, questions, answers)

    print("\n" + " " * 10 + "".join(f"{name:>19}" for name in results))
    for number in range(len(cases)):
        places = "".join(f"{places[number]:19}" for places in results.values())
        print(f"question {number + 1:2}" + places[1:])
    found = [sum(place <= LIMIT for place in places) for places in results.values()]
    print(f"top {LIMIT}    " + "".join(f"{count:19}" for count in found))


if __name__ == "__main__":
    main()
