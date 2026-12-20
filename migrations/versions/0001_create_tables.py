"""Create tables for git history and GitHub discussions. See docs/schema.md."""

from alembic import op

revision = "0001"
down_revision = None


def upgrade() -> None:
    op.execute("""
        CREATE TABLE repositories (
            id    bigint GENERATED ALWAYS AS IDENTITY,
            name  text NOT NULL UNIQUE,
            PRIMARY KEY (id)
        )
    """)
    op.execute("""
        CREATE TABLE commits (
            repo_id       bigint NOT NULL REFERENCES repositories (id),
            sha           text NOT NULL,
            author        text NOT NULL,
            authored_at   timestamptz NOT NULL,
            committed_at  timestamptz NOT NULL,
            message       text NOT NULL,
            PRIMARY KEY (repo_id, sha)
        )
    """)
    op.execute("""
        CREATE TABLE files_changed (
            repo_id     bigint NOT NULL,
            commit_sha  text NOT NULL,
            path        text NOT NULL,
            added       integer,
            deleted     integer,
            diff        text,
            PRIMARY KEY (repo_id, commit_sha, path),
            FOREIGN KEY (repo_id, commit_sha) REFERENCES commits (repo_id, sha)
        )
    """)
    op.execute("""
        CREATE TABLE pull_requests (
            repo_id     bigint NOT NULL REFERENCES repositories (id),
            number      integer NOT NULL,
            title       text NOT NULL,
            body        text,
            author      text,
            state       text NOT NULL,
            created_at  timestamptz NOT NULL,
            merged_at   timestamptz,
            PRIMARY KEY (repo_id, number)
        )
    """)
    op.execute("""
        CREATE TABLE issues (
            repo_id     bigint NOT NULL REFERENCES repositories (id),
            number      integer NOT NULL,
            title       text NOT NULL,
            body        text,
            author      text,
            state       text NOT NULL,
            created_at  timestamptz NOT NULL,
            closed_at   timestamptz,
            PRIMARY KEY (repo_id, number)
        )
    """)
    op.execute("""
        CREATE TABLE comments (
            kind        text NOT NULL CHECK (kind IN ('discussion', 'code', 'review')),
            id          bigint NOT NULL,
            repo_id     bigint NOT NULL REFERENCES repositories (id),
            number      integer NOT NULL,
            author      text,
            body        text,
            created_at  timestamptz NOT NULL,
            PRIMARY KEY (kind, id)
        )
    """)


def downgrade() -> None:
    """Delete the tables together with their data."""
    # A table can be dropped only after the tables that refer to it.
    op.execute("DROP TABLE comments")
    op.execute("DROP TABLE issues")
    op.execute("DROP TABLE pull_requests")
    op.execute("DROP TABLE files_changed")
    op.execute("DROP TABLE commits")
    op.execute("DROP TABLE repositories")
