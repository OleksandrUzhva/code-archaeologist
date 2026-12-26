import json
from pathlib import Path

from archaeologist.run_log import RunLog, create_log


def test_every_event_is_a_separate_line(tmp_path: Path) -> None:
    log = RunLog(tmp_path / "run.jsonl")

    log.write("start", question="Почему?\nПо шагам")
    log.write("end", complete=True)

    text = log.path.read_text(encoding="utf-8")
    assert "Почему?" in text  # letters stay readable
    first, second = [json.loads(line) for line in text.splitlines()]
    assert first["time"].endswith("+00:00")
    assert (first["event"], first["question"]) == ("start", "Почему?\nПо шагам")
    assert (second["event"], second["complete"]) == ("end", True)


def test_every_investigation_gets_its_own_file(tmp_path: Path) -> None:
    folder = tmp_path / "new" / "logs"

    first, second = create_log(folder), create_log(folder)

    assert folder.is_dir()
    assert first.path != second.path
    assert first.path.suffix == ".jsonl"
