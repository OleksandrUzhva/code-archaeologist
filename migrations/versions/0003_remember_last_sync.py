"""Remember when the GitHub data of a repository was last updated."""

from alembic import op

revision = "0003"
down_revision = "0002"


def upgrade() -> None:
    op.execute("""
        ALTER TABLE repositories
            ADD COLUMN github_synced_at timestamptz,
            ADD COLUMN github_full_sync_at timestamptz
    """)


def downgrade() -> None:
    op.execute("""
        ALTER TABLE repositories
            DROP COLUMN github_synced_at,
            DROP COLUMN github_full_sync_at
    """)
