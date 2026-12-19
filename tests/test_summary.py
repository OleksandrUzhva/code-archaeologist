import pytest
from pydantic import ValidationError

from archaeologist.summary import CommitSummary


def make_data(**changes) -> dict:
    """Return valid data with some fields replaced or added."""
    data = {
        "change_type": "fix",
        "what_changed": "Login no longer crashes on an empty password",
        "reason": "Users reported the crash",
        "confidence": "high",
    }
    return data | changes


def test_valid_data_is_accepted():
    summary = CommitSummary(**make_data())

    assert summary.change_type == "fix"
    assert summary.reason == "Users reported the crash"


def test_unknown_reason_is_accepted_as_none():
    assert CommitSummary(**make_data(reason=None)).reason is None


@pytest.mark.parametrize(
    ("changes", "message"),
    [
        ({"change_type": "docs"}, "Input should be 'fix', 'feature', 'refactoring' or 'other'"),
        ({"confidence": 0.9}, "Input should be 'low', 'medium' or 'high'"),
        ({"what_changed": ""}, "the field 'what_changed' is empty"),
        ({"what_changed": "   "}, "the field 'what_changed' is empty"),
        ({"reason": ""}, "the field 'reason' is empty"),
        ({"author": "Anna"}, "Extra inputs are not permitted"),
    ],
)
def test_bad_data_is_rejected_with_clear_message(changes, message):
    with pytest.raises(ValidationError, match=message):
        CommitSummary(**make_data(**changes))


def test_missing_reason_is_rejected():
    data = make_data()
    del data["reason"]

    with pytest.raises(ValidationError, match="Field required"):
        CommitSummary(**data)
