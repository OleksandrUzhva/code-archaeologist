"""Remember which text and which model every embedding was made from."""

from alembic import op

revision = "0005"
down_revision = "0004"


def upgrade() -> None:
    for table in ("commits", "pull_requests"):
        op.execute(f"""
            ALTER TABLE {table}
                ADD COLUMN embedding_hash text,
                ADD COLUMN embedding_model text
        """)


def downgrade() -> None:
    for table in ("commits", "pull_requests"):
        op.execute(f"""
            ALTER TABLE {table}
                DROP COLUMN embedding_hash,
                DROP COLUMN embedding_model
        """)
