import psycopg
import pytest
from fastapi.testclient import TestClient

from archaeologist import db
from archaeologist.api import app

client = TestClient(app)


def test_health_is_ok_when_database_answers(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(db, "server_version", lambda: "18.0")

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok", "database": "ok"}


def test_health_is_503_without_details_when_database_is_down(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def fail() -> str:
        raise psycopg.OperationalError("connection to 10.0.0.5 failed for user secret_user")

    monkeypatch.setattr(db, "server_version", fail)

    response = client.get("/health")

    assert response.status_code == 503
    # The exact match also proves that the host and user name did not leak.
    assert response.json() == {"status": "error", "database": "unavailable"}
