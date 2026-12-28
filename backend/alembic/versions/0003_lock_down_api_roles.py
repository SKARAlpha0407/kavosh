"""Keep the tables private on Supabase

Supabase serves tables in the public schema over its Data API. Row level
security with no policies denies every request made with the public API key.
The backend is unaffected: it connects as the tables' owner, which bypasses it.

Revision ID: 0003_lock_down_api_roles
Revises: 0002_search_answers
Create Date: 2026-12-28
"""

from alembic import op

revision = "0003_lock_down_api_roles"
down_revision = "0002_search_answers"
branch_labels = None
depends_on = None

TABLES = ("papers", "paper_embeddings", "paper_insights", "search_answers", "alembic_version")


def upgrade() -> None:
    for table in TABLES:
        op.execute(f"ALTER TABLE {table} ENABLE ROW LEVEL SECURITY")
        # These roles exist only on Supabase; elsewhere this does nothing.
        op.execute(
            f"""
            DO $$
            DECLARE r text;
            BEGIN
              FOR r IN SELECT rolname FROM pg_roles WHERE rolname IN ('anon', 'authenticated') LOOP
                EXECUTE format('REVOKE ALL ON TABLE {table} FROM %I', r);
              END LOOP;
            END $$
            """
        )


def downgrade() -> None:
    # Revoked grants are not restored: nothing in this project uses them.
    for table in TABLES:
        op.execute(f"ALTER TABLE {table} DISABLE ROW LEVEL SECURITY")
