"""Pages and JSON API."""
from __future__ import annotations

import json

from flask import Blueprint, current_app, g, render_template

from .auth import login_required
from .game import reset_bankroll, rolling_return

bp = Blueprint("main", __name__)


def player_state(player_id: int) -> dict:
    cfg = current_app.config["GAME"]
    p = g.db.execute(
        """SELECT p.username, p.bankroll_cents, p.lifetime_profit_cents, p.spins, p.resets, p.recent_payouts, a.state
           FROM players p JOIN agents a ON a.player_id = p.id AND a.game = 'slots' WHERE p.id = ?""",
        (player_id,),
    ).fetchone()
    agent = json.loads(p["state"])
    curve = g.db.execute(
        "SELECT spins, rolling_return FROM curve_points WHERE player_id = ? ORDER BY spins", (player_id,)
    ).fetchall()
    recent = json.loads(p["recent_payouts"])
    return {
        "username": p["username"],
        "bankroll": p["bankroll_cents"] / 100,
        "lifetime_profit": p["lifetime_profit_cents"] / 100,
        "spins": p["spins"],
        "resets": p["resets"],
        "epsilon": agent["epsilon"],
        "active": p["bankroll_cents"] >= cfg.bet_cents,
        "bet": cfg.bet_cents / 100,
        "machines": [
            {"id": m.id, "estimate": agent["values"][i], "pulls": agent["counts"][i]}
            for i, m in enumerate(cfg.machines)
        ],
        "rolling_return": rolling_return(recent, cfg.bet_cents),
        "rolling_window": cfg.rolling_window,
        "curve": [[r["spins"], round(r["rolling_return"], 4)] for r in curve],
    }


@bp.route("/")
@login_required
def index():
    return render_template("index.html")


@bp.route("/api/state")
@login_required
def api_state():
    return player_state(g.user["id"])


@bp.route("/api/reset", methods=["POST"])
@login_required
def api_reset():
    if not reset_bankroll(g.db, g.user["id"], current_app.config["GAME"]):
        return {"error": "You can only reset when the bankroll can't cover a bet."}, 409
    return player_state(g.user["id"])


@bp.route("/leaderboard")
@login_required
def leaderboard():
    rows = g.db.execute(
        """SELECT username, lifetime_profit_cents, bankroll_cents, spins, resets FROM players
           ORDER BY lifetime_profit_cents DESC, spins DESC, username_lower ASC"""
    ).fetchall()
    return render_template("leaderboard.html", rows=rows)


@bp.route("/health")
def health():
    ticker = current_app.extensions.get("ticker")
    ok = ticker is not None and ticker.is_healthy()
    try:
        g.db.execute("SELECT 1").fetchone()
    except Exception:
        ok = False
    body = {"status": "ok" if ok else "unhealthy", "tick_thread": bool(ticker and ticker.is_healthy())}
    return body, 200 if ok else 503
