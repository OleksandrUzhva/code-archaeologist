import os

import pytest

from archaeologist import db


@pytest.mark.skipif("POSTGRES_HOST" not in os.environ, reason="needs a running database")
def test_server_version_comes_from_real_database() -> None:
    assert db.server_version().startswith("18")
