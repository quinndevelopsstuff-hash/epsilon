"""Owner commands, run on the Pi: python -m app.cli init-db | reset-password <user>"""
from __future__ import annotations

import argparse
import getpass
import sys

from . import db
from .auth import hash_password, validate_password
from .config import Settings


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m app.cli")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("init-db", help="create the SQLite database, or migrate it to the latest schema")
    rp = sub.add_parser("reset-password", help="set a new password for a player")
    rp.add_argument("username")
    args = parser.parse_args(argv)

    settings = Settings.from_env()
    started_at = db.init_db(settings.db_path)

    if args.cmd == "init-db":
        note = f", upgraded from schema v{started_at}" if 0 < started_at < db.LATEST_VERSION else ""
        print(f"Database ready: {settings.db_path} (schema v{db.LATEST_VERSION}{note})")
        return 0

    conn = db.connect(settings.db_path)
    row = conn.execute("SELECT id, username FROM players WHERE username_lower = ?", (args.username.lower(),)).fetchone()
    if row is None:
        print(f"No player named {args.username!r}.", file=sys.stderr)
        return 1
    if not sys.stdin.isatty():
        print("reset-password needs a terminal to read the new password.", file=sys.stderr)
        return 1
    password = getpass.getpass(f"New password for {row['username']}: ")
    error = validate_password(password)
    if error:
        print(error, file=sys.stderr)
        return 1
    if getpass.getpass("Type it again: ") != password:
        print("The passwords don't match. Nothing changed.", file=sys.stderr)
        return 1
    # Bumping auth_version signs the player out everywhere.
    conn.execute(
        "UPDATE players SET password_hash = ?, auth_version = auth_version + 1 WHERE id = ?",
        (hash_password(password), row["id"]),
    )
    conn.close()
    print(f"Password updated for {row['username']}. Their existing sessions are signed out.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
