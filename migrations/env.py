"""Alembic runs this file for every command that needs the database."""

import logging

from alembic import context
from sqlalchemy import create_engine, pool

from archaeologist.db import connect

# Show which migrations are being applied.
logging.basicConfig(format="%(message)s")
logging.getLogger("alembic").setLevel(logging.INFO)

if context.is_offline_mode():
    raise SystemExit("Offline mode (--sql) is not supported: migrations need the database.")

# The address and the password come from the same POSTGRES_* variables as in the application.
engine = create_engine("postgresql+psycopg://", creator=connect, poolclass=pool.NullPool)

with engine.connect() as connection:
    context.configure(connection=connection)
    # If a migration fails halfway, PostgreSQL undoes all of its changes.
    with context.begin_transaction():
        context.run_migrations()
