"""Pages and JSON API."""
from __future__ import annotations

from flask import Blueprint, current_app, g, render_template, request

from .auth import login_required
from .game import load_players, reset_bankroll, rolling_return, take_welcome_back
from .shop import (PurchaseError, agent_count, bet_cents, buy, effective_floor, exploration_unlocked, set_explore_floor,
                   shop_rows, spins_per_tick, stage1_cleared)

bp = Blueprint("main", __name__)


def player_state(player_id: int, welcome: dict | None = None) -> dict:
    cfg = current_app.config["GAME"]
    econ = cfg.econ
    row, p = load_players(g.db, cfg, player_id=player_id)[0]
    bet = bet_cents(econ, p.levels)
    curves: dict[int, list] = {}
    for r in g.db.execute(
        "SELECT agent_id, spins, rolling_return FROM curve_points WHERE player_id = ? ORDER BY spins", (player_id,)
    ):
        curves.setdefault(r["agent_id"], []).append([r["spins"], round(r["rolling_return"], 4)])
    agents = []
    for i, slot in enumerate(p.agents):
        a = slot.agent
        agents.append({
            "slot": i,
            "name": f"Agent {i + 1}",
            "epsilon": a.epsilon,
            "spins": slot.spins,
            "machines": [
                {"id": m.id, "estimate": float(a.values[j]), "pulls": int(a.counts[j])}
                for j, m in enumerate(cfg.machines)
            ],
            "rolling_return": rolling_return(slot.recent),
            "curve": curves.get(slot.id, []),
        })
    cleared = stage1_cleared(econ, p.levels)
    return {
        "username": row["username"],
        "bankroll": row["bankroll_cents"] / 100,
        "lifetime_profit": row["lifetime_profit_cents"] / 100,
        "spins": row["spins"],
        "resets": row["resets"],
        "active_seconds": row["active_seconds"],
        "active": row["bankroll_cents"] >= bet,
        "bet": bet / 100,
        "spins_per_second": spins_per_tick(econ, p.levels) * econ.ticks_per_second * agent_count(p.levels),
        "rolling_window": cfg.rolling_window,
        "agents": agents,
        "shop": shop_rows(econ, p.levels, row["bankroll_cents"]),
        "explore": {
            "unlocked": exploration_unlocked(p.levels),
            "floor": effective_floor(cfg, p.levels, p.explore_floor),
            "min": econ.explore_floor_min,
            "max": econ.explore_floor_max,
        },
        "stage1": {"cleared": cleared, "seconds": row["stage1_seconds"]},
        "welcome": welcome,
    }


@bp.route("/")
@login_required
def index():
    row = g.db.execute("SELECT stage1_seconds FROM players WHERE id = ?", (g.user["id"],)).fetchone()
    return render_template("index.html", stage1={"cleared": row["stage1_seconds"] is not None,
                                                  "seconds": row["stage1_seconds"]},
                           reserve_bets=current_app.config["GAME"].econ.reserve_bets)


@bp.route("/api/state")
@login_required
def api_state():
    welcome = take_welcome_back(g.db, g.user["id"])
    return player_state(g.user["id"], welcome)


@bp.route("/api/reset", methods=["POST"])
@login_required
def api_reset():
    if not reset_bankroll(g.db, g.user["id"], current_app.config["GAME"]):
        return {"error": "You can only reset when the bankroll can't cover a bet."}, 409
    return player_state(g.user["id"])


def _json_body() -> dict:
    body = request.get_json(silent=True)
    return body if isinstance(body, dict) else {}


@bp.route("/api/buy", methods=["POST"])
@login_required
def api_buy():
    name = _json_body().get("upgrade")
    cfg = current_app.config["GAME"]
    if not isinstance(name, str) or name not in {u.name for u in cfg.econ.upgrades}:
        return {"error": "Unknown upgrade.", "reason": "unknown"}, 400
    try:
        buy(g.db, g.user["id"], name, cfg)
    except PurchaseError as e:
        return {"error": e.check.message, "reason": e.check.reason}, 409
    return player_state(g.user["id"])


@bp.route("/api/explore", methods=["POST"])
@login_required
def api_explore():
    floor = _json_body().get("floor")
    if isinstance(floor, bool) or not isinstance(floor, (int, float)):
        return {"error": "floor must be a number."}, 400
    try:
        set_explore_floor(g.db, g.user["id"], float(floor), current_app.config["GAME"])
    except ValueError as e:
        return {"error": str(e)}, 400
    except PermissionError as e:
        return {"error": str(e)}, 409
    return player_state(g.user["id"])


@bp.route("/leaderboard")
@login_required
def leaderboard():
    tab = request.args.get("tab", "profit")
    if tab == "stage1":
        rows = g.db.execute(
            """SELECT username, stage1_seconds FROM players WHERE stage1_seconds IS NOT NULL
               ORDER BY stage1_seconds ASC, username_lower ASC"""
        ).fetchall()
    else:
        tab = "profit"
        rows = g.db.execute(
            """SELECT username, lifetime_profit_cents, bankroll_cents, spins, resets FROM players
               ORDER BY lifetime_profit_cents DESC, spins DESC, username_lower ASC"""
        ).fetchall()
    return render_template("leaderboard.html", rows=rows, tab=tab)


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
