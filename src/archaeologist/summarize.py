"""Summarize commits of a local git repository with the language model."""

import subprocess
from pathlib import Path

import httpx2

from archaeologist.ask import chat, estimate_cost
from archaeologist.summary import CommitSummary

PROMPT_FILE = Path(__file__).parent / "prompts" / "summarize_commit.md"

# The model sees 4096 tokens at once. Longer input would be cut without a warning.
MAX_COMMIT_CHARS = 9000


def read_commit(repo: str, sha: str) -> str:
    """Return the message and the diff of one commit."""
    result = subprocess.run(
        ["git", "-C", repo, "show", "--format=Message:%n%B", "--end-of-options", sha],
        capture_output=True,
        encoding="utf-8",
        errors="replace",
    )
    if result.returncode != 0:
        raise ValueError(f"Git cannot read the commit: {result.stderr.strip()}")
    return result.stdout


def summarize(commit: str) -> tuple[CommitSummary, dict]:
    """Ask the model about the commit, return the validated summary and the raw answer."""
    if len(commit) > MAX_COMMIT_CHARS:
        raise ValueError(f"The commit is too long: {len(commit)} characters of {MAX_COMMIT_CHARS}")
    prompt = PROMPT_FILE.read_text(encoding="utf-8").strip()
    answer = chat(prompt, commit, schema=CommitSummary.model_json_schema())
    return CommitSummary.model_validate_json(answer["text"]), answer


def summarize_all(repo: str, shas: list[str]) -> list[str]:
    """Print a summary of every commit and return the ones that failed."""
    failed = []
    for sha in shas:
        try:
            commit = read_commit(repo, sha)
            summary, answer = summarize(commit)
        # These problems concern one commit, so the rest can still be processed.
        except (ValueError, RuntimeError, httpx2.TimeoutException) as error:
            print(f"=== {sha}: SKIPPED\n{error}\n")
            failed.append(sha)
            continue
        print(f"=== {sha}: {commit.splitlines()[1]}")
        print(f"type:       {summary.change_type}")
        print(f"changed:    {summary.what_changed}")
        print(f"reason:     {summary.reason}")
        print(f"confidence: {summary.confidence}")
        tokens_in, tokens_out = answer["input_tokens"], answer["output_tokens"]
        cost = estimate_cost(tokens_in, tokens_out)
        print(f"tokens:     {tokens_in} in, {tokens_out} out")
        print(f"cost:       free locally, about ${cost:.5f} with Claude Haiku 5.5\n")
    return failed
