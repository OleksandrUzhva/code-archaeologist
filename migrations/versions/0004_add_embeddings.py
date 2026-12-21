"""Add embeddings to commits and pull requests for search by meaning."""

from alembic import op

revision = "0004"
down_revision = "0003"


def upgrade() -> None:
    op.execute("CREATE EXTENSION vector")
    # The embedding model returns 1024 numbers. An empty value means "not calculated yet".
    op.execute("ALTER TABLE commits ADD COLUMN embedding vector(1024)")
    op.execute("ALTER TABLE pull_requests ADD COLUMN embedding vector(1024)")


def downgrade() -> None:
    op.execute("ALTER TABLE pull_requests DROP COLUMN embedding")
    op.execute("ALTER TABLE commits DROP COLUMN embedding")
    op.execute("DROP EXTENSION vector")
