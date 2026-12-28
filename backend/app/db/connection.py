import os

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import make_url
from sqlalchemy.orm import Session, sessionmaker

# Load backend/.env here too, so Alembic and the scripts use the same database
# as the server. Variables that are already set win.
load_dotenv(os.path.join(os.path.dirname(__file__), "..", "..", ".env"))

DEFAULT_DATABASE_URL = "postgresql://shreyaskumarrai@localhost:5432/research"


def is_supabase(host: str | None) -> bool:
    return bool(host) and host.endswith((".supabase.co", ".supabase.com"))


def normalize_url(raw: str) -> str:
    """Accept a connection string as hosts hand it out (postgres:// or
    postgresql://), use the installed driver (psycopg 3), and require TLS on
    Supabase, where the driver would otherwise allow a plaintext fallback."""
    url = make_url(raw.strip())
    if url.drivername in {"postgres", "postgresql"}:
        url = url.set(drivername="postgresql+psycopg")
    if is_supabase(url.host) and "sslmode" not in url.query:
        url = url.update_query_dict({"sslmode": "require"})
    return url.render_as_string(hide_password=False)


def connect_args(url: str) -> dict:
    # Fail fast when the database is unreachable (for example a paused project)
    # instead of holding the search open.
    args: dict = {"connect_timeout": 10}
    parsed = make_url(url)
    if is_supabase(parsed.host) and parsed.port == 6543:
        # Supabase's transaction pooler does not support prepared statements.
        args["prepare_threshold"] = None
    return args


DATABASE_URL = normalize_url(os.environ.get("DATABASE_URL") or DEFAULT_DATABASE_URL)
CONNECT_ARGS = connect_args(DATABASE_URL)

# At most 10 connections: hosted poolers cap clients per project. Recycling
# avoids reusing a connection the pooler has already closed.
engine = create_engine(
    DATABASE_URL,
    pool_pre_ping=True,
    pool_size=5,
    max_overflow=5,
    pool_recycle=300,
    connect_args=CONNECT_ARGS,
)
SessionLocal = sessionmaker(
    bind=engine, class_=Session, autocommit=False, autoflush=False, expire_on_commit=False
)
