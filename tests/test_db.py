import os

import pytest

from archaeologist import db

# Skipping is handy on a laptop. In CI it would hide that the database was never checked,
# so there a missing configuration must fail the test. GitHub Actions always sets CI=true.
no_database = "POSTGRES_HOST" not in os.environ and "CI" not in os.environ


@pytest.mark.skipif(no_database, reason="needs a running database")
def test_server_version_comes_from_real_database() -> None:
    assert db.server_version().startswith("18")
