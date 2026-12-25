"""Compare the ways of searching on the questions of both projects.

Usage: uv run --env-file .env python benchmarks/search_ways.py [way ...]

The way best needs the running reranker. The queries of Claude come from the file of
search_metrics.py, so Claude is asked only about new questions.
"""

import sys

from common import PROJECTS
from search_metrics import measure_all

from archaeologist.context import MAX_RECORDS, WAY
from archaeologist.metrics import get_mrr, get_recall

WAYS = ("words", "meaning", "both", "best")
MODEL = "claude"


def compare(places: list[int | None], base: list[int | None]) -> str:
    """Count the questions where the right record reaches the model in only one of the two ways."""

    def reaches(place: int | None) -> bool:
        return place is not None and place <= MAX_RECORDS

    pairs = [(reaches(a), reaches(b)) for a, b in zip(places, base, strict=True)]
    return f"+{pairs.count((True, False))} -{pairs.count((False, True))}"


if __name__ == "__main__":
    # The way of ask is always measured: the others are compared with it.
    ways = [way for way in WAYS if way == WAY or way in (sys.argv[1:] or WAYS)]
    found = {
        way: {
            name: [place for place, _ in measure_all(MODEL, project, way)]
            for name, project in PROJECTS.items()
        }
        for way in ways
    }
    for name in [*PROJECTS, "all"]:
        print(f"\n{name}: way, recall@10, recall@8, MRR, questions won and lost against {WAY}")
        for way in ways:
            places, base = (
                sum(found[one].values(), []) if name == "all" else found[one][name]
                for one in (way, WAY)
            )
            numbers = (get_recall(places, 10), get_recall(places, 8), get_mrr(places))
            print(f"  {way:8}", *(f"{number:.2f}" for number in numbers), compare(places, base))
    print("\nPlaces:")
    for way in ways:
        for name, places in found[way].items():
            print(f"  {way:8} {name:14} {places}")
