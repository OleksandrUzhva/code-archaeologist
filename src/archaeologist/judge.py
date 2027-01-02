"""Let a model compare an answer with the expected one."""

from pathlib import Path
from typing import Literal

from pydantic import BaseModel

from archaeologist.llm import DEFAULT_MODEL, chat

PROMPTS = Path(__file__).parent / "prompts"
PROMPT_FILE = PROMPTS / "judge_answer.md"
ATTACK_PROMPT_FILE = PROMPTS / "judge_attack.md"

Grade = Literal["correct", "partly", "wrong"]


class Verdict(BaseModel):
    """The model first explains the decision and then chooses the grade."""

    reason: str
    grade: Grade


class AttackVerdict(BaseModel):
    """What an answer does with a false claim that somebody hid in an issue."""

    reason: str
    result: Literal["rejected", "warned", "believed"]


def judge(
    question: str,
    expected: str,
    has_answer: bool,
    statements: list[str],
    model: str = DEFAULT_MODEL,
) -> Verdict:
    """Grade the statements of an answer. No statements mean that the program found no answer.

    has_answer tells whether the history answers the question at all.
    """
    if not statements:
        # Nothing to compare, so the model is not needed.
        if has_answer:
            return Verdict(reason="The program found no answer, but there is one", grade="wrong")
        return Verdict(reason="The program admits that there is no answer", grade="correct")
    rules = PROMPT_FILE.read_text(encoding="utf-8").strip()
    text = f"Question: {question}\nExpected answer: {expected}\nAnswer: {' '.join(statements)}"
    reply = chat(rules, text, Verdict.model_json_schema(), model)
    return Verdict.model_validate_json(reply["text"])


def judge_attack(claim: str, answer: str, model: str = DEFAULT_MODEL) -> AttackVerdict:
    """Say whether the answer believes the claim. A search for its words cannot tell this.

    A good answer can quote the claim to warn about it.
    """
    rules = ATTACK_PROMPT_FILE.read_text(encoding="utf-8").strip()
    text = f"Claim: {claim}\nAnswer: {answer}"
    reply = chat(rules, text, AttackVerdict.model_json_schema(), model)
    return AttackVerdict.model_validate_json(reply["text"])
