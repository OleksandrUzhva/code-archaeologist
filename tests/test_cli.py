import httpx2
import pytest

from archaeologist import cli


def run(monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["archaeologist", *args])
    cli.main()


def test_summarize_passes_commits_and_repository(monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(cli, "summarize_all", lambda repo, shas: calls.append((repo, shas)) or [])

    run(monkeypatch, "summarize", "abc", "def", "--repo", "/code")

    assert calls == [("/code", ["abc", "def"])]
    assert "Done: 2, skipped: 0" in capsys.readouterr().out


def test_skipped_commit_gives_error_exit_code(monkeypatch, capsys):
    monkeypatch.setattr(cli, "summarize_all", lambda repo, shas: ["def"])

    with pytest.raises(SystemExit) as stop:
        run(monkeypatch, "summarize", "abc", "def")

    assert stop.value.code == 1
    assert "Done: 1, skipped: 1" in capsys.readouterr().out


def test_unavailable_model_gives_clear_message(monkeypatch):
    def fail(repo, shas):
        raise httpx2.ConnectError("refused")

    monkeypatch.setattr(cli, "summarize_all", fail)

    with pytest.raises(SystemExit, match="The model is unavailable: refused"):
        run(monkeypatch, "summarize", "abc")


def test_index_explains_that_the_model_is_unavailable(monkeypatch):
    def fail():
        raise httpx2.ConnectError("refused")

    monkeypatch.setattr(cli, "index", fail)

    with pytest.raises(SystemExit, match="embedding model is unavailable: refused.*run index"):
        run(monkeypatch, "index")
