import pytest

from archaeologist.metrics import get_mrr, get_recall


def test_recall_depends_on_how_many_records_are_used():
    places = [1, 9, 15, 3]

    assert get_recall(places, 10) == 3 / 4
    assert get_recall(places, 8) == 2 / 4


def test_recall_includes_the_last_place():
    assert get_recall([10], 10) == 1


def test_recall_counts_questions_without_a_right_record():
    assert get_recall([1, 2, None], 10) == pytest.approx(2 / 3)


def test_mrr_is_the_mean_of_the_points():
    assert get_mrr([1, 2, None]) == pytest.approx(0.5)


def test_mrr_tells_the_first_place_from_the_tenth():
    first, tenth = [1] * 25, [10] * 25

    assert get_recall(first, 10) == get_recall(tenth, 10) == 1
    assert get_mrr(first) == pytest.approx(1)
    assert get_mrr(tenth) == pytest.approx(0.1)
