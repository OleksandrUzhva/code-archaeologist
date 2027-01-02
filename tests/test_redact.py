import pytest

from archaeologist.redact import is_secret_name, redact

# Invented keys. They are put together here, so that scanners of repositories do not report them.
GITHUB = "ghp_" + "a1B2" * 9
STRIPE = "sk-" + "live-8f3a8f3a8f3a8f3a"
AMAZON = "AKIA" + "ABCDEFGH12345678"
PRIVATE = "-----BEGIN RSA " + "PRIVATE KEY-----\nabc\n-----END RSA PRIVATE KEY-----"


def test_our_own_secret_is_hidden_anywhere(monkeypatch) -> None:
    monkeypatch.setenv("POSTGRES_PASSWORD", "correct-horse")
    monkeypatch.setenv("POSTGRES_USER", "archaeologist")
    data = {"url": "db://archaeologist:correct-horse@host", "steps": [{"n": 1}, "correct-horse"]}

    assert redact(data) == {"url": "db://archaeologist:***@host", "steps": [{"n": 1}, "***"]}


@pytest.mark.parametrize("key", [GITHUB, STRIPE, AMAZON, PRIVATE])
def test_key_of_a_stranger_is_hidden_by_its_shape(key: str) -> None:
    assert redact(f"My settings: API_KEY={key} do not work") == (
        "My settings: API_KEY=*** do not work"
    )


@pytest.mark.parametrize(
    "text",
    [
        "app.secret_key = os.environ['SECRET_KEY']",
        "commit 96c97dec1b2f4c0a8d7e6f5a4b3c2d1e0f9a8b7c",
        "flask-sk-theme and risk-based-authentication-of-users",
    ],
)
def test_usual_text_stays(text: str) -> None:
    assert redact(text) == text


def test_short_value_is_not_hidden(monkeypatch) -> None:
    monkeypatch.setenv("SOME_TOKEN", "test")

    assert redact("the test passed") == "the test passed"


def test_secrets_are_known_by_name() -> None:
    names = ["GITHUB_TOKEN", "POSTGRES_PASSWORD", "LANGFUSE_SECRET_KEY", "POSTGRES_HOST", "PATH"]

    assert [is_secret_name(name) for name in names] == [True, True, True, False, False]
