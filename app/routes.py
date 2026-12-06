"""Pages and JSON API."""
from __future__ import annotations

from flask import Blueprint, current_app, g, render_template, request

from .auth import login_required
from .blackjack import BUCKET_LABELS, BlackjackAgent, basic_grid
from .game import (AgentSlot, SeatError, assign_game, game_lock, load_players, load_seats, reset_bankroll, retrain,
                   rolling_return, take_notice, take_welcome_back)
from .shop import (GAMES, PurchaseError, agent_count, bet_cents, bj_unit_cents, blackjack_unlocked, buy, check_assign,
                   counting_unlocked, effective_floor, exploration_unlocked, retrain_unlocked, set_explore_floor,
                   shop_rows, spins_per_tick, stage1_cleared, stage2_cleared)

bp = Blueprint("main", __name__)


def _blackjack_view(cfg, a: BlackjackAgent, levels: dict) -> dict:
    view = {"agreement": a.agreement(), "grid": a.greedy_grid(), "hands": a.hands, "counting": False}
    if counting_unlocked(cfg, levels):
        view["counting"] = True
        ram = levels.get("ram", 0)
        cap = cfg.bj.max_multiplier(ram)
        view["spread"] = cap
        view["practice"] = a.practice
        view["watched"] = a.watched
        view["practice_per_hand"] = cfg.bj.practice_hands(levels.get("gpu", 0))
        view["bet_table"] = [
            {"bucket": label,
             "multiplier": 0 if cfg.bj.sit_out and a.bet_estimate(i) <= 0 else a.greedy_multiplier(i, cap),
             "estimate": round(a.bet_estimate(i), 4),
             "hands": a.bet_counts[i]}
            for i, label in enumerate(BUCKET_LABELS)
        ]
        shoe = a.shoe
        view["count"] = None if shoe is None else {"running": shoe.running, "true": shoe.true_count,
                                                   "decks_left": round(shoe.decks_remaining, 1)}
    return view


def _seat_view(cfg, slot_no: int, game: str, memory: AgentSlot | None, curves: dict, levels: dict,
               seats: dict[int, str]) -> dict:
    view: dict = {"slot": slot_no, "name": f"Agent {slot_no + 1}", "game": game, "options": {}}
    for option in GAMES:
        check = check_assign(cfg.econ, levels, seats, slot_no, option)
        view["options"][option] = {"ok": check.ok, "reason": check.reason, "message": check.message}
    if memory is None:
        view["waiting"] = "Waiting for the Blackjack table: the slots are full."
        return view
    a = memory.agent
    view.update({
        "epsilon": a.epsilon,
        "spins": memory.spins,
        "rolling_return": rolling_return(memory.recent),
        "curve": curves.get(memory.id, []),
    })
    if game == "blackjack":
        view["blackjack"] = _blackjack_view(cfg, a, levels)  # type: ignore[arg-type]
    else:
        view["machines"] = [
            {"id": m.id, "estimate": float(a.values[j]), "pulls": int(a.counts[j])}  # type: ignore[attr-defined]
            for j, m in enumerate(cfg.machines)
        ]
    return view


def player_state(player_id: int, welcome: dict | None = None) -> dict:
    cfg = current_app.config["GAME"]
    econ = cfg.econ
    with game_lock:  # blackjack memories are shared with the tick thread
        row, p = load_players(g.db, cfg, player_id=player_id, cache=current_app.extensions.get("bj_cache"))[0]
        seats = load_seats(g.db, player_id)
        curves: dict[int, list] = {}
        for r in g.db.execute(
            "SELECT agent_id, spins, rolling_return FROM curve_points WHERE player_id = ? ORDER BY spins", (player_id,)
        ):
            curves.setdefault(r["agent_id"], []).append([r["spins"], round(r["rolling_return"], 4)])
        notice = take_notice(g.db, player_id)       # shown once, e.g. "slots now have 1 seat"
        by_seat = {m.seat: m for m in p.agents}
        agents = [_seat_view(cfg, slot_no, game, by_seat.get(slot_no), curves, p.levels, seats)
                  for slot_no, game in seats.items()]
    bet = bet_cents(econ, p.levels)
    cleared = stage1_cleared(econ, p.levels)
    on = {gm: sum(1 for x in seats.values() if x == gm) for gm in ("slots", "blackjack")}
    return {
        "username": row["username"],
        "bankroll": row["bankroll_cents"] / 100,
        "lifetime_profit": row["lifetime_profit_cents"] / 100,
        "spins": row["spins"],
        "resets": row["resets"],
        "active_seconds": row["active_seconds"],
        "active": row["bankroll_cents"] >= bet,
        "bet": bet / 100,
        "spins_per_second": spins_per_tick(econ, p.levels) * econ.ticks_per_second * on["slots"],
        "hands_per_second": spins_per_tick(econ, p.levels) * econ.ticks_per_second * cfg.bj.hands_per_spin
                            * on["blackjack"],
        "hands": row["hands"],
        "unit": bj_unit_cents(econ, p.levels) / 100,
        "slots_seats": econ.slots_seats,
        "rolling_window": cfg.rolling_window,
        "agents": agents,
        "agent_count": agent_count(p.levels),
        "shop": shop_rows(econ, p.levels, row["bankroll_cents"]),
        "shop2": shop_rows(econ, p.levels, row["bankroll_cents"], stage=2) if cleared else [],
        "blackjack_owned": blackjack_unlocked(p.levels),
        "retrain_owned": retrain_unlocked(p.levels),
        "basic_grid": basic_grid(cfg.bj.dealer_hits_soft17) if blackjack_unlocked(p.levels) else None,
        "explore": {
            "unlocked": exploration_unlocked(p.levels),
            "floor": effective_floor(cfg, p.levels, p.explore_floor),
            "min": econ.explore_floor_min,
            "max": econ.explore_floor_max,
        },
        "stage1": {"cleared": cleared, "seconds": row["stage1_seconds"]},
        "stage2": {"cleared": stage2_cleared(econ, p.levels), "seconds": row["stage2_seconds"]},
        "welcome": welcome,
        "notice": notice,
    }


@bp.route("/")
@login_required
def index():
    row = g.db.execute("SELECT stage1_seconds, stage2_seconds FROM players WHERE id = ?", (g.user["id"],)).fetchone()
    return render_template("index.html", stage1={"cleared": row["stage1_seconds"] is not None,
                                                  "seconds": row["stage1_seconds"]},
                           stage2={"cleared": row["stage2_seconds"] is not None, "seconds": row["stage2_seconds"]},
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
    if not isinstance(name, str) or name not in {u.name for u in cfg.econ.all_upgrades}:
        return {"error": "Unknown upgrade.", "reason": "unknown"}, 400
    try:
        buy(g.db, g.user["id"], name, cfg)
    except PurchaseError as e:
        return {"error": e.check.message, "reason": e.check.reason}, 409
    return player_state(g.user["id"])


def _seat_body() -> tuple[int, str] | None:
    body = _json_body()
    slot, game = body.get("slot"), body.get("game")
    if isinstance(slot, bool) or not isinstance(slot, int) or not isinstance(game, str):
        return None
    return slot, game


@bp.route("/api/assign", methods=["POST"])
@login_required
def api_assign():
    parsed = _seat_body()
    if parsed is None:
        return {"error": "slot must be a number and game a string.", "reason": "unknown"}, 400
    try:
        assign_game(g.db, g.user["id"], *parsed, current_app.config["GAME"])
    except SeatError as e:
        return {"error": e.check.message, "reason": e.check.reason}, 400 if e.check.reason == "unknown" else 409
    return player_state(g.user["id"])


@bp.route("/api/retrain", methods=["POST"])
@login_required
def api_retrain():
    parsed = _seat_body()
    if parsed is None:
        return {"error": "slot must be a number and game a string.", "reason": "unknown"}, 400
    try:
        retrain(g.db, g.user["id"], *parsed, current_app.config["GAME"], current_app.extensions.get("bj_cache"))
    except SeatError as e:
        return {"error": e.check.message, "reason": e.check.reason}, 400 if e.check.reason == "unknown" else 409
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
    if tab in ("stage1", "stage2"):
        column = f"{tab}_seconds"  # one of two fixed column names, never user text
        rows = g.db.execute(
            f"""SELECT username, {column} AS seconds FROM players WHERE {column} IS NOT NULL
                ORDER BY {column} ASC, username_lower ASC"""
        ).fetchall()
    else:
        tab = "profit"
        rows = g.db.execute(
            """SELECT username, lifetime_profit_cents, bankroll_cents, spins, hands, resets FROM players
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
