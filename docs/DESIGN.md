# Epsilon design doc

> **To do:** paste the full Epsilon design doc here. The Phase 1 brief says this file should hold a copy of it.
> Until then, this page lists what Phase 1 built and where later phases plug in.

## Phase 1 (built)

- Accounts: signup with an invite code, login, logout.
- One slot game with five machines, one epsilon-greedy bandit agent per player, a bankroll and a server-side tick loop.
- Game page (live bankroll, machine estimates, learning curve) and leaderboard.
- One-command setup (`setup.sh`) and server control (`run.sh`) for a Raspberry Pi 5.

## Left for later phases

Upgrade shop, blackjack, hardware tiers, heat, the manager, cheating and offline progress.

## Extension points

- **Per-player state in SQLite.** `players` holds money and counters. `agents` holds one row per (player, game), with `kind` naming the agent class and `state` holding its JSON snapshot, so a player can later have a blackjack agent beside the slots agent. New tables (upgrades, hardware, heat) can key on `players.id`.
- **`GAME_SPEED`.** Set in `.env` and passed to the `Ticker` (tick interval = 1s / `GAME_SPEED`). Later income sources should scale by `current_app.config["GAME_SPEED"]` too.
- **Agent interface.** `app/agents.py` defines `Agent` with `choose()`, `update(action, reward)`, `to_state()` and `from_state()`. Register a new agent with `@register` and give it a unique `kind`; the tick loop rebuilds agents from SQLite by `kind`.
- **Game config.** Machine odds and bet sizes live in `app/machines.json`. The `GameConfig` dataclass in `app/config.py` holds the epsilon schedule and curve settings.
- **Tick loop.** `app/game.py: tick()` runs every active player in one transaction under `game_lock`. Further per-tick systems (heat decay, the manager) belong there.
- **One worker.** The tick loop is a thread inside the single gunicorn worker. In-memory rate limits rely on the same fact. Running more workers would need an external lock and a shared limiter.

## Balance note from Phase 1

Machine 5 (8% × 13.0 = $1.04 per $1) is very noisy: one spin's payout has a standard deviation of about $3.50, while the gap to machine 4 is 7¢. With epsilon decaying to 0.05 within about 3,600 spins, the agent ends up preferring machine 5 in roughly 45% of runs after 5,000 spins (machine 4: ~20%). Machine 5 is still the most common final choice. Most early agents lose their $100 before they learn, which suits an upgrade shop (better agents, slower decay, bigger bankrolls) as the Phase 2 hook.
