"""Connection strings as Supabase hands them out. No database is contacted."""
import pytest
from sqlalchemy.engine import make_url

from backend.app.db.connection import connect_args, normalize_url

POOLER = "postgresql://postgres.abc:p%40ss%25w@aws-1-ap-south-1.pooler.supabase.com:{}/postgres"


@pytest.mark.parametrize("scheme", ["postgres", "postgresql", "postgresql+psycopg"])
def test_every_scheme_uses_the_installed_driver(scheme):
    assert make_url(normalize_url(f"{scheme}://u:p@localhost:5432/db")).drivername == "postgresql+psycopg"


def test_supabase_requires_tls_and_keeps_the_password():
    url = make_url(normalize_url(POOLER.format(5432)))
    assert url.query["sslmode"] == "require"
    assert (url.username, url.password) == ("postgres.abc", "p@ss%w")


def test_an_explicit_sslmode_wins_and_local_urls_are_left_alone():
    strict = normalize_url(POOLER.format(5432) + "?sslmode=verify-full")
    assert make_url(strict).query["sslmode"] == "verify-full"
    assert "sslmode" not in make_url(normalize_url("postgresql://u@localhost/db")).query


def test_prepared_statements_are_off_only_for_the_transaction_pooler():
    assert connect_args(POOLER.format(6543))["prepare_threshold"] is None
    assert "prepare_threshold" not in connect_args(POOLER.format(5432))


def test_a_lookalike_host_is_not_treated_as_supabase():
    assert "sslmode" not in make_url(normalize_url("postgresql://u:p@evilsupabase.com/db")).query
