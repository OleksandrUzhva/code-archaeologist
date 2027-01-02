"""Keep the replies of the model, so that a repeated question is free."""

from alembic import op

revision = "0009"
down_revision = "0008"


def upgrade() -> None:
    op.execute("""
        CREATE TABLE saved_replies (
            request_hash text PRIMARY KEY,
            reply text NOT NULL,
            created_at timestamptz NOT NULL DEFAULT now()
        )
    """)


def downgrade() -> None:
    op.execute("DROP TABLE saved_replies")
