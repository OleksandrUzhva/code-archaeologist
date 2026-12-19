"""Structured description of a commit."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, ValidationInfo, field_validator


class CommitSummary(BaseModel):
    # An unknown field means that the answer does not follow the format, so do not hide it.
    model_config = ConfigDict(extra="forbid")

    change_type: Literal["fix", "feature", "refactoring", "other"]
    what_changed: str
    reason: str | None  # None means that the commit does not show the reason
    confidence: Literal["low", "medium", "high"]

    @field_validator("reason", mode="before")
    @classmethod
    def null_word_means_unknown(cls, value: object) -> object:
        # Small models write the word "null" instead of a real null.
        if isinstance(value, str) and value.strip().lower() in ("null", "none"):
            return None
        return value

    @field_validator("what_changed", "reason")
    @classmethod
    def must_not_be_blank(cls, value: str | None, info: ValidationInfo) -> str | None:
        if value is not None and not value.strip():
            raise ValueError(f"the field '{info.field_name}' is empty, it must contain text")
        return value
