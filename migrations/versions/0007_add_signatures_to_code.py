"""Remember which function or class every piece of code belongs to."""

from alembic import op

revision = "0007"
down_revision = "0006"

COLUMNS = "UNIQUE (repo_id, path, start_line)"


def upgrade() -> None:
    # Empty for the code outside functions and classes.
    op.execute("ALTER TABLE code_chunks ADD COLUMN signature text")
    # When functions move, a piece can take the line of another one that has not moved yet.
    # The deferred check looks only at the final result, at the end of the transaction.
    op.execute("ALTER TABLE code_chunks DROP CONSTRAINT code_chunks_repo_id_path_start_line_key")
    op.execute(f"ALTER TABLE code_chunks ADD {COLUMNS} DEFERRABLE INITIALLY DEFERRED")


def downgrade() -> None:
    op.execute("ALTER TABLE code_chunks DROP CONSTRAINT code_chunks_repo_id_path_start_line_key")
    op.execute(f"ALTER TABLE code_chunks ADD {COLUMNS}")
    op.execute("ALTER TABLE code_chunks DROP COLUMN signature")
