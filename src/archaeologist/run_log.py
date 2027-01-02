"""Save every step of an investigation to a file, so that a wrong answer can be explained later."""

import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

from archaeologist.redact import redact

FOLDER = Path("logs")


@dataclass
class RunLog:
    """A file with one JSON object per line: what happened, when, and the details."""

    path: Path

    def write(self, event: str, **details: object) -> None:
        """Add an event at once: if the program stops, everything before that is already saved.

        Logs are easy to share, so passwords and keys are hidden.
        """
        record = {"time": datetime.now(UTC).isoformat(timespec="seconds"), "event": event}
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(redact(record | details), ensure_ascii=False) + "\n")


def create_log(folder: Path = FOLDER) -> RunLog:
    """Choose a new file for one investigation, its name is the current time in UTC."""
    folder.mkdir(parents=True, exist_ok=True)
    return RunLog(folder / f"{datetime.now(UTC):%Y-%m-%dT%H-%M-%S-%f}.jsonl")
