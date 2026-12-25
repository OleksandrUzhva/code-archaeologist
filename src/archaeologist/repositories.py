"""Choose one of the repositories saved in the database."""

from archaeologist import db


def choose_repository(name: str | None = None) -> str | None:
    """Return the full name of the repository, such as pallets/flask.

    The owner can be left out. Without a name the only saved repository is chosen: answers must not
    mix several projects. None means that nothing is saved yet.
    """
    with db.connect() as conn:
        saved = [name for (name,) in conn.execute("SELECT name FROM repositories ORDER BY name")]
    if not saved:
        return None
    names = ", ".join(saved)
    if name is None:
        if len(saved) > 1:
            raise ValueError(f"Choose a repository with --repo: {names}")
        return saved[0]
    found = [one for one in saved if name.lower() in (one.lower(), one.lower().split("/")[-1])]
    if len(found) != 1:
        raise ValueError(f"There is no single repository {name}. Saved: {names}")
    return found[0]
