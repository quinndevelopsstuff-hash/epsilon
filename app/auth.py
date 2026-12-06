"""Signup with an invite code, login, logout."""
from __future__ import annotations

import hmac
import logging
import re
import sqlite3
from functools import wraps

from flask import (Blueprint, current_app, flash, g, redirect, render_template, request, session, url_for)
from werkzeug.security import check_password_hash, generate_password_hash

from .game import create_player_agent

log = logging.getLogger(__name__)
bp = Blueprint("auth", __name__)

USERNAME_RE = re.compile(r"^[A-Za-z0-9_]{3,20}$")
MIN_PASSWORD = 8
MAX_PASSWORD = 256
LOGIN_ERROR = "Wrong username or password."
# Checked against when the username doesn't exist, so a miss takes as long as a wrong password.
_DUMMY_HASH = generate_password_hash("not-a-real-password", method="scrypt")


def hash_password(password: str) -> str:
    return generate_password_hash(password, method="scrypt")


def validate_username(username: str) -> str | None:
    if not USERNAME_RE.fullmatch(username):
        return "Username must be 3 to 20 characters: letters, digits or underscore."
    return None


def validate_password(password: str) -> str | None:
    if len(password) < MIN_PASSWORD:
        return f"Password must be at least {MIN_PASSWORD} characters."
    if len(password) > MAX_PASSWORD:
        return f"Password must be at most {MAX_PASSWORD} characters."
    return None


def client_ip() -> str:
    return request.remote_addr or "unknown"


def load_current_user() -> None:
    g.user = None
    user_id = session.get("user_id")
    if user_id is None:
        return
    row = g.db.execute("SELECT id, username, auth_version FROM players WHERE id = ?", (user_id,)).fetchone()
    # auth_version changes on a password reset, which signs out every existing session.
    if row is None or row["auth_version"] != session.get("auth_version"):
        session.clear()
        return
    g.user = row


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if g.user is None:
            if request.path.startswith("/api/"):
                return {"error": "login required"}, 401
            return redirect(url_for("auth.login", next=request.path))
        return view(*args, **kwargs)
    return wrapped


def _safe_next(target: str | None) -> str:
    if target and target.startswith("/") and not target.startswith("//") and "\\" not in target:
        return target
    return url_for("main.index")


def _start_session(user_id: int, auth_version: int) -> None:
    session.clear()
    session.permanent = True
    session["user_id"] = user_id
    session["auth_version"] = auth_version


@bp.route("/signup", methods=["GET", "POST"])
def signup():
    if g.user is not None:
        return redirect(url_for("main.index"))
    if request.method == "GET":
        return render_template("signup.html")

    limiter = current_app.extensions["signup_limiter"]
    ip = client_ip()
    if limiter.blocked(ip):
        mins = -(-limiter.retry_after(ip) // 60)
        flash(f"Too many signup attempts. Try again in {mins} minute{'s' if mins != 1 else ''}.", "error")
        return render_template("signup.html"), 429
    limiter.hit(ip)

    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")
    invite = request.form.get("invite_code", "").strip()
    expected = current_app.config["INVITE_CODE"]

    error = None
    if not expected or not hmac.compare_digest(invite.upper().encode(), expected.upper().encode()):
        error = "That invite code isn't right."
    else:
        error = validate_username(username) or validate_password(password)
    if error:
        flash(error, "error")
        return render_template("signup.html", username=username), 400

    cfg = current_app.config["GAME"]
    conn = g.db
    try:
        conn.execute("BEGIN IMMEDIATE")
        cur = conn.execute(
            "INSERT INTO players (username, username_lower, password_hash, bankroll_cents) VALUES (?, ?, ?, ?)",
            (username, username.lower(), hash_password(password), cfg.starting_bankroll_cents),
        )
        create_player_agent(conn, cur.lastrowid, cfg)
        conn.execute("COMMIT")
    except sqlite3.IntegrityError:
        conn.execute("ROLLBACK")
        flash("That username is taken.", "error")
        return render_template("signup.html", username=username), 400
    except Exception:
        conn.execute("ROLLBACK")
        raise

    log.info("new player signed up: %s", username)
    _start_session(cur.lastrowid, 1)
    return redirect(url_for("main.index"))


@bp.route("/login", methods=["GET", "POST"])
def login():
    if g.user is not None:
        return redirect(url_for("main.index"))
    if request.method == "GET":
        return render_template("login.html", next=request.args.get("next", ""))

    username = request.form.get("username", "").strip()
    password = request.form.get("password", "")
    next_url = request.form.get("next", "")
    limiter = current_app.extensions["login_limiter"]
    key = (client_ip(), username.lower())

    if limiter.blocked(key):
        mins = -(-limiter.retry_after(key) // 60)
        flash(f"Too many failed attempts. Try again in {mins} minute{'s' if mins != 1 else ''}.", "error")
        return render_template("login.html", username=username, next=next_url), 429

    row = g.db.execute(
        "SELECT id, password_hash, auth_version FROM players WHERE username_lower = ?", (username.lower(),)
    ).fetchone()
    ok = check_password_hash(row["password_hash"] if row else _DUMMY_HASH, password[:MAX_PASSWORD])
    if not row or not ok:
        limiter.hit(key)
        log.info("failed login for username %r from %s", username[:40], key[0])
        flash(LOGIN_ERROR, "error")
        return render_template("login.html", username=username, next=next_url), 401

    limiter.clear(key)
    _start_session(row["id"], row["auth_version"])
    return redirect(_safe_next(next_url))


@bp.route("/logout", methods=["POST"])
def logout():
    session.clear()
    return redirect(url_for("auth.login"))
