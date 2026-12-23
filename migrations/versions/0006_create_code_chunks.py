"""Store the code of the repository in pieces for search by meaning."""

from alembic import op

revision = "0006"
down_revision = "0005"


def upgrade() -> None:
    op.execute("""
        CREATE TABLE code_chunks (
            id bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
            repo_id bigint NOT NULL REFERENCES repositories (id),
            path text NOT NULL,
            start_line integer NOT NULL,
            end_line integer NOT NULL,
            content text NOT NULL,
            embedding vector(1024),
            embedding_hash text,
            embedding_model text,
            UNIQUE (repo_id, path, start_line)
        )
    """)


def downgrade() -> None:
    op.execute("DROP TABLE code_chunks")
