"""Prepare commits, pull requests and code for search by words."""

from alembic import op

revision = "0008"
down_revision = "0007"

TEXTS = {
    "commits": "message",
    "pull_requests": "title || ' ' || coalesce(body, '')",
    "code_chunks": "path || ' ' || coalesce(signature, '') || ' ' || content",
}


def upgrade() -> None:
    # PostgreSQL splits before_first_request into separate words and drops "before" as too common,
    # so names with an underscore are also added as they are.
    # It takes request.cookies for the address of a site, so the dots are replaced with spaces.
    # A dot before a digit stays: it is a part of a version, such as 2.3.
    op.execute(r"""
        CREATE FUNCTION search_words(source text) RETURNS tsvector
        LANGUAGE sql IMMUTABLE PARALLEL SAFE AS $$
            SELECT to_tsvector('pg_catalog.english', regexp_replace(source, '[./](?!\d)', ' ', 'g'))
                || coalesce(array_to_tsvector(array_agg(DISTINCT lower(name[1]))), '')
            FROM regexp_matches(source, '\w+', 'g') AS name
            WHERE strpos(name[1], '_') > 0 AND length(name[1]) < 200
        $$
    """)
    for table, text in TEXTS.items():
        # The database fills this column itself and updates it together with the text.
        op.execute(f"""
            ALTER TABLE {table}
                ADD COLUMN words tsvector GENERATED ALWAYS AS (search_words({text})) STORED
        """)
        op.execute(f"CREATE INDEX {table}_words ON {table} USING gin (words)")


def downgrade() -> None:
    for table in TEXTS:
        op.execute(f"ALTER TABLE {table} DROP COLUMN words")
    op.execute("DROP FUNCTION search_words")
