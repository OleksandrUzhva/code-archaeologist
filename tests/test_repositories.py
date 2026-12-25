import pytest

from archaeologist.repositories import choose_repository


@pytest.fixture
def save(migrated_database):
    migrated_database.autocommit = True

    def add(*names: str) -> None:
        for name in names:
            migrated_database.execute("INSERT INTO repositories (name) VALUES (%s)", [name])

    return add


def test_only_repository_is_chosen_without_a_name(save):
    save("pallets/flask")

    assert choose_repository() == "pallets/flask"


def test_several_repositories_need_a_choice(save):
    save("pallets/flask", "pytest-dev/pytest")

    with pytest.raises(ValueError, match="--repo: pallets/flask, pytest-dev/pytest"):
        choose_repository()


@pytest.mark.parametrize("name", ["pallets/flask", "flask", "Flask"])
def test_repository_is_found_by_its_full_or_short_name(save, name):
    save("pallets/flask", "pallets/flask-website")

    assert choose_repository(name) == "pallets/flask"


@pytest.mark.parametrize("name", ["django", "docs"])
def test_unknown_or_ambiguous_name_is_an_error(save, name):
    save("one/docs", "two/docs")

    with pytest.raises(ValueError, match=f"no single repository {name}"):
        choose_repository(name)


def test_empty_database_has_nothing_to_choose(save):
    assert choose_repository() is None
