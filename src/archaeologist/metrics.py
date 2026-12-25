"""Numbers that show how well the search finds the expected records.

Every question gives one place: where the first right record is, or None if it was not found.
"""

from collections.abc import Sequence

Places = Sequence[int | None]


def get_recall(places: Places, top: int) -> float:
    """Return the share of the questions with a right record among the first ones."""
    return sum(place is not None and place <= top for place in places) / len(places)


def get_mrr(places: Places) -> float:
    """Return the mean reciprocal rank: 1 if the right record is always first.

    The second place gives a half, the third one a third, a record that was not found gives 0.
    """
    return sum(1 / place for place in places if place is not None) / len(places)
