"""Summarize commits of a local git repository with the language model."""

import subprocess
import sys

import httpx2

from archaeologist.ask import chat
from archaeologist.summary import CommitSummary

PROMPT = """You describe one git commit. You get its message and its diff.

change_type:
- fix: something worked incorrectly and now works correctly
- feature: a new ability was added
- refactoring: the code was reorganized but behaves as before, or a dependency was updated
- other: everything else, for example documentation

what_changed: one sentence about the change, not just a file name.
If the change only affects tests or test tools, say so.

reason: why the author made the change.
Write it only if the author states it in the commit message. Otherwise set it to null.
Do not guess the reason from the diff and do not repeat the title.

confidence:
- high: the author states the reason
- medium: it is clear what changed, but the reason is not stated
- low: it is not clear what changed"""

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


def summarize(commit: str) -> CommitSummary:
    """Ask the model about the commit and validate its answer."""
    if len(commit) > MAX_COMMIT_CHARS:
        raise ValueError(f"The commit is too long: {len(commit)} characters of {MAX_COMMIT_CHARS}")
    answer = chat(PROMPT, commit, schema=CommitSummary.model_json_schema())
    return CommitSummary.model_validate_json(answer["text"])


def summarize_all(repo: str, shas: list[str]) -> list[str]:
    """Print a summary of every commit and return the ones that failed."""
    failed = []
    for sha in shas:
        try:
            commit = read_commit(repo, sha)
            summary = summarize(commit)
        # These problems concern one commit, so the rest can still be processed.
        except (ValueError, RuntimeError, httpx2.TimeoutException) as error:
            print(f"=== {sha}: SKIPPED\n{error}\n")
            failed.append(sha)
            continue
        print(f"=== {sha}: {commit.splitlines()[1]}")
        print(f"type:       {summary.change_type}")
        print(f"changed:    {summary.what_changed}")
        print(f"reason:     {summary.reason}")
        print(f"confidence: {summary.confidence}\n")
    return failed


if __name__ == "__main__":
    repo, *shas = sys.argv[1:]
    try:
        failed = summarize_all(repo, shas)
    # The model is unavailable, so every other commit would fail as well.
    except httpx2.HTTPError as error:
        sys.exit(f"The model is unavailable: {error}")
    print(f"Done: {len(shas) - len(failed)}, skipped: {len(failed)}")
    if failed:
        sys.exit(1)
