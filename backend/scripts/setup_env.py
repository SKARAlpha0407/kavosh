"""Fill in backend/.env by pasting the secrets into hidden prompts.

    python backend/scripts/setup_env.py --host <pooler-host> --user postgres.<project-ref>

The database password is tested before anything is saved, and symbols in it are
encoded for you. Nothing you paste is shown on screen. Other lines in the file
are kept.
"""
import argparse
import os
from getpass import getpass

import psycopg
from sqlalchemy.engine import URL

ENV_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")


def update_env(path: str, values: dict[str, str]) -> None:
    """Set the given variables, keep every other line, and keep the file private."""
    lines = open(path, encoding="utf-8").read().splitlines() if os.path.exists(path) else []
    left = dict(values)
    for i, line in enumerate(lines):
        name = line.split("=", 1)[0].strip()
        if "=" in line and name in left:
            lines[i] = f"{name}={left.pop(name)}"
    lines += [f"{k}={v}" for k, v in left.items()]
    tmp = path + ".tmp"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    os.replace(tmp, path)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", required=True)
    ap.add_argument("--user", required=True)
    args = ap.parse_args()

    print("Paste each value and press Enter. Nothing will appear as you paste; that is normal.\n")
    # Few attempts: Supabase temporarily blocks an address after repeated failures.
    for attempt in range(2):
        password = getpass("1. Supabase database password: ").strip()
        if not password:
            raise SystemExit("No password entered. Nothing was saved.")
        try:
            psycopg.connect(host=args.host, port=5432, user=args.user, password=password,
                            dbname="postgres", sslmode="require", connect_timeout=15).close()
            break
        except psycopg.OperationalError as e:
            if "password" not in str(e).lower():
                raise SystemExit(f"Could not connect, so nothing was saved: {str(e).splitlines()[0]}")
            print("   Supabase rejected that password." + (" Try once more.\n" if attempt == 0 else ""))
    else:
        raise SystemExit("Nothing was saved. Reset the password in the Supabase dashboard, then run this again.")
    print("   Connected.\n")

    url = URL.create("postgresql", args.user, password, args.host, 5432, "postgres")
    values = {"DATABASE_URL": url.render_as_string(hide_password=False)}
    groq = getpass("2. Groq API key (Enter to skip for now): ").strip()
    if groq:
        values["GROQ_API_KEY"] = groq
    update_env(ENV_PATH, values)
    print("   Saved to backend/.env." + ("" if groq else " No Groq key yet: AI summaries stay off."))


if __name__ == "__main__":
    main()
