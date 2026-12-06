"""Epsilon: an idle game where ML agents gamble for the player."""
from __future__ import annotations

import atexit
import logging
import os
from datetime import timedelta

from flask import Flask, g, render_template

from . import db
from .config import Settings, load_game_config
from .game import MemoryCache, Presence, Ticker, enforce_slots_limit_all
from .security import (LocalProxyFix, RateLimiter, SessionInterface, check_csrf, csrf_token,
                       set_security_headers)

log = logging.getLogger(__name__)


def format_mmss(seconds: float | None) -> str:
    """Play time as minutes:seconds, e.g. 2468.4 -> '41:08'."""
    if seconds is None:
        return ""
    total = int(round(seconds))
    return f"{total // 60}:{total % 60:02d}"


def create_app(settings: Settings | None = None, start_ticker: bool | None = None, test_config: dict | None = None) -> Flask:
    settings = settings or Settings.from_env()
    if not settings.secret_key or settings.secret_key == "change-me":
        raise RuntimeError("SECRET_KEY is not set. Run ./setup.sh or copy .env.example to .env.")
    if not settings.invite_code:
        raise RuntimeError("INVITE_CODE is not set. Run ./setup.sh or edit .env.")

    if not logging.getLogger().handlers:
        logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")

    app = Flask(__name__)
    app.config.update(
        SECRET_KEY=settings.secret_key,
        INVITE_CODE=settings.invite_code,
        DB_PATH=settings.db_path,
        GAME_SPEED=settings.game_speed,
        GAME=load_game_config(),
        SESSION_COOKIE_HTTPONLY=True,
        SESSION_COOKIE_SAMESITE="Lax",
        SESSION_COOKIE_NAME="epsilon_session",
        PERMANENT_SESSION_LIFETIME=timedelta(days=30),
        MAX_CONTENT_LENGTH=64 * 1024,
    )
    if test_config:
        app.config.update(test_config)

    app.session_interface = SessionInterface()
    app.wsgi_app = LocalProxyFix(app.wsgi_app)
    app.extensions["login_limiter"] = RateLimiter(limit=5, window_seconds=15 * 60)
    app.extensions["signup_limiter"] = RateLimiter(limit=10, window_seconds=60 * 60)

    db.init_db(settings.db_path)  # creates or migrates the schema
    _conn = db.connect(settings.db_path)
    try:
        enforce_slots_limit_all(_conn, app.config["GAME"])   # one slots seat for players already in Stage 2
    finally:
        _conn.close()
    presence = Presence(app.config["GAME"].econ.active_window_seconds)
    app.extensions["presence"] = presence
    app.extensions["bj_cache"] = MemoryCache()  # blackjack memories between ticks (shared with the ticker)

    from .auth import bp as auth_bp, load_current_user
    from .routes import bp as main_bp
    app.register_blueprint(auth_bp)
    app.register_blueprint(main_bp)

    @app.before_request
    def _before():
        g.db = db.connect(app.config["DB_PATH"])
        check_csrf()
        load_current_user()
        if g.user is not None:
            presence.seen(g.user["id"])  # any request counts as active play

    @app.teardown_request
    def _close_db(exc):
        conn = g.pop("db", None)
        if conn is not None:
            conn.close()

    app.after_request(set_security_headers)
    app.jinja_env.globals["csrf_token"] = csrf_token
    app.jinja_env.filters["mmss"] = format_mmss

    @app.errorhandler(400)
    @app.errorhandler(404)
    @app.errorhandler(405)
    @app.errorhandler(413)
    def _error(err):
        from flask import request
        if request.path.startswith("/api/"):
            return {"error": err.description}, err.code
        return render_template("error.html", error=err), err.code

    if start_ticker is None:
        start_ticker = os.environ.get("EPSILON_NO_TICKER") != "1"
    if start_ticker:
        ticker = Ticker(settings.db_path, app.config["GAME"], settings.game_speed, presence=presence,
                        cache=app.extensions["bj_cache"])
        ticker.start()
        app.extensions["ticker"] = ticker
        atexit.register(ticker.stop)  # saves blackjack memories when the worker exits

    log.info("Epsilon ready (db=%s, game_speed=%s)", settings.db_path, settings.game_speed)
    return app
