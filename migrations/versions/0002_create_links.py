"""Create the table of links between commits, pull requests and issues."""

from alembic import op

revision = "0002"
down_revision = "0001"


def upgrade() -> None:
    op.execute("""
        CREATE TABLE links (
            repo_id        bigint NOT NULL REFERENCES repositories (id),
            source_kind    text NOT NULL CHECK (source_kind IN ('commit', 'pull_request')),
            source_id      text NOT NULL,
            kind           text NOT NULL CHECK (kind IN ('mentions', 'closes', 'part_of')),
            target_number  integer NOT NULL,
            PRIMARY KEY (repo_id, source_kind, source_id, kind, target_number)
        )
    """)


def downgrade() -> None:
    op.execute("DROP TABLE links")
