"""Copy the local Kavosh database to Supabase and prove the copy is identical.

    python backend/scripts/migrate_to_supabase.py --check   # connect and report only
    python backend/scripts/migrate_to_supabase.py           # create the tables and copy

The target is DATABASE_URL (backend/.env); the source is the local `research`
database, which is only read. Everything is copied in one transaction and
committed only if every table matches the source, so a failure leaves no
partial copy. A target that already holds other data is never touched.
"""
import argparse
import os
import subprocess
import sys

import psycopg
from psycopg import sql
from sqlalchemy.engine import make_url

BACKEND = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, BACKEND)

from app.db.connection import is_supabase, normalize_url  # noqa: E402  (also loads backend/.env)

# Parents before children, for the foreign keys.
TABLES = ("papers", "paper_embeddings", "paper_insights", "search_answers")


def die(message: str) -> None:
    sys.exit(f"\nSTOPPED: {message}")


def connect(url: str, **kwargs) -> psycopg.Connection:
    conn = psycopg.connect(
        make_url(url).set(drivername="postgresql").render_as_string(hide_password=False),
        connect_timeout=15, prepare_threshold=None, **kwargs,
    )
    # Same text output on both sides, so the rows can be compared.
    conn.execute("SET TIME ZONE 'UTC'")
    conn.execute("SET datestyle = 'ISO, YMD'")
    conn.execute("SET extra_float_digits = 1")
    conn.execute("SET statement_timeout = '10min'")
    conn.commit()
    return conn


def columns(conn, table: str) -> list[str]:
    return [r[0] for r in conn.execute(
        "SELECT column_name FROM information_schema.columns "
        "WHERE table_schema = 'public' AND table_name = %s ORDER BY ordinal_position", (table,))]


def fingerprint(conn, table: str, cols: list[str]) -> tuple[int, str]:
    """Row count and a hash over every value of every row, in any order."""
    row = sql.SQL("ROW({})::text").format(sql.SQL(", ").join(map(sql.Identifier, cols)))
    query = sql.SQL(
        "SELECT count(*), coalesce(md5(string_agg(h, '' ORDER BY h COLLATE \"C\")), '') "
        "FROM (SELECT md5({row}) AS h FROM {table}) s"
    ).format(row=row, table=sql.Identifier("public", table))
    return conn.execute(query).fetchone()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default="postgresql://localhost:5432/research")
    ap.add_argument("--check", action="store_true", help="connect and report; change nothing")
    ap.add_argument("--allow-non-supabase", action="store_true", help="for a rehearsal on another server")
    args = ap.parse_args()

    raw = os.environ.get("DATABASE_URL", "").strip()
    if not raw:
        die("DATABASE_URL is empty. Put the Supabase Session pooler string in backend/.env.")
    if "[" in raw:
        die("DATABASE_URL still has a [PLACEHOLDER]. Replace it with your database password.")
    try:
        target_url = normalize_url(raw)
        host, port = make_url(target_url).host, make_url(target_url).port
    except Exception:
        die("DATABASE_URL is not a valid connection string. Percent-encode symbols in the password.")
    if not is_supabase(host) and not args.allow_non_supabase:
        die(f"DATABASE_URL points at {host}, not Supabase.")
    if is_supabase(host) and port == 6543:
        die("This is the transaction pooler (port 6543). Copy the Session pooler string (port 5432).")

    try:
        source = connect(normalize_url(args.source))
    except psycopg.OperationalError as e:
        die(f"cannot open the local database: {e}")
    try:
        target = connect(target_url)
    except psycopg.OperationalError as e:
        hint = ""
        if host.startswith("db."):
            hint = " This is the direct host, which needs IPv6. Use the Session pooler string instead."
        die(f"cannot connect to {host}:{port}.{hint}\n{e}")

    # One snapshot for the whole copy, and no way to write to the source.
    source.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ, READ ONLY")
    cols = {t: columns(source, t) for t in TABLES}
    want = {t: fingerprint(source, t, cols[t]) for t in TABLES}
    version = target.execute("SHOW server_version").fetchone()[0]
    print(f"Source: {args.source}\nTarget: {host}:{port}, Postgres {version}")
    for t in TABLES:
        print(f"  {t:<17} {want[t][0]:>6} rows to copy")

    existing = {t for t in TABLES if columns(target, t)}
    filled = {t for t in existing if target.execute(
        sql.SQL("SELECT EXISTS (SELECT 1 FROM {})").format(sql.Identifier("public", t))).fetchone()[0]}
    target.rollback()
    if filled:
        same = existing == set(TABLES) and all(fingerprint(target, t, cols[t]) == want[t] for t in TABLES)
        target.rollback()
        if same:
            print("\nAlready migrated: every row matches the source. Nothing to do.")
            return
        die(f"the target already has different rows in {', '.join(sorted(filled))}. Nothing was changed.")
    if args.check:
        print("\nCheck passed: both databases are reachable and the target is empty. Nothing was changed.")
        return

    print("\nCreating the tables...")
    result = subprocess.run([sys.executable, "-m", "alembic", "upgrade", "head"], cwd=BACKEND,
                            env={**os.environ, "DATABASE_URL": target_url}, capture_output=True, text=True)
    if result.returncode:
        reason = next((ln for ln in result.stderr.splitlines() if ln.startswith("psycopg.")), result.stderr[-500:])
        die(f"could not create the tables, so nothing was copied: {reason}")

    print("\nCopying...")
    try:
        with target.transaction():
            for t in TABLES:
                if set(columns(target, t)) != set(cols[t]):
                    raise RuntimeError(f"{t} has different columns on the two databases")
                names = sql.SQL(", ").join(map(sql.Identifier, cols[t]))
                table = sql.Identifier("public", t)
                with source.cursor().copy(sql.SQL("COPY {} ({}) TO STDOUT").format(table, names)) as out, \
                        target.cursor().copy(sql.SQL("COPY {} ({}) FROM STDIN").format(table, names)) as into:
                    for block in out:
                        into.write(block)
                got = fingerprint(target, t, cols[t])
                if got != want[t]:
                    raise RuntimeError(f"{t} does not match the source; the copy was rolled back")
                print(f"  {t:<17} {got[0]:>6} rows, contents identical")
    except (RuntimeError, psycopg.Error) as e:
        die(f"nothing was copied: {str(e).splitlines()[0]}")
    for t in TABLES:
        target.execute(sql.SQL("ANALYZE {}").format(sql.Identifier("public", t)))
    target.commit()

    open_tables = [r[0] for r in target.execute(
        "SELECT c.relname FROM pg_class c JOIN pg_namespace n ON n.oid = c.relnamespace "
        "WHERE n.nspname = 'public' AND c.relkind = 'r' AND NOT c.relrowsecurity "
        "AND c.relname = ANY(%s)", ([*TABLES, "alembic_version"],))]
    if open_tables:
        die(f"copied, but row level security is off on {', '.join(open_tables)}. Do not share the API key yet.")
    print("\nDone. Every row matches, and the public API key cannot read the tables.")


if __name__ == "__main__":
    main()
