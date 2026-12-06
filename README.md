# Epsilon

An idle game where ML agents gamble for you. Each player gets an epsilon-greedy bandit agent that plays five slot machines with hidden odds. Watch it learn which machine pays best, or go broke trying.

It is a small Flask server built to run on a Raspberry Pi 5. Phases 1 and 2 are built: accounts, the slot game with learning agents, the Stage 1 upgrade shop, active and away play, and a pacing bot. See [`docs/DESIGN.md`](docs/DESIGN.md) for the full plan.

## Install on the Pi

```bash
git clone https://github.com/quinndevelopsstuff-hash/epsilon.git
cd epsilon
./setup.sh
```

`setup.sh` checks for Python 3.10+, creates `.venv`, installs the requirements, and walks you through the settings. Press Enter at each prompt to accept the generated or default value. It then creates the database, starts the server in the background and checks that it's healthy.

At the end it prints a summary with the local URL and the **invite code** your friends need to sign up.

- If `systemd` and `sudo` are available (they are on Raspberry Pi OS), it installs `epsilon.service`, running as your user and starting on boot. Otherwise it runs the server with `nohup`, with the PID file and log in `data/`.
- Re-running `./setup.sh` is safe: it keeps your `.env`, doesn't duplicate the service, and restarts the server so code changes (after `git pull`) take effect.
- Options: `--non-interactive` accepts every default, and `--no-start` sets everything up without starting the server.

### Settings (`.env`)

| Variable | Default | What it does |
| --- | --- | --- |
| `SECRET_KEY` | 64 random hex characters | Signs session cookies. |
| `INVITE_CODE` | e.g. `EPSILON-7K2Q-9XMD` | Required at signup (not case-sensitive). |
| `PORT` | `8765` | Port the server listens on. |
| `DB_PATH` | `./data/epsilon.db` | SQLite file. |
| `GAME_SPEED` | `1.0` | Multiplies the tick rate, for pacing tests. |
| `HOST` (optional) | `0.0.0.0` | Set `127.0.0.1` to keep it off your LAN (Funnel still works). |

`.env` is mode 600 and ignored by git. After editing it, run `./run.sh restart`.

## Day to day

```bash
./run.sh status            # running? healthy?
./run.sh start             # also: stop, restart
./run.sh logs              # last 100 lines; add -f to follow
./run.sh reset-password <user>
```

These work the same in systemd and nohup mode. In systemd mode, `start`, `stop` and `restart` use `sudo systemctl`, and `logs` reads the journal.

## Exposing it publicly with Tailscale Funnel

If `tailscale` is installed, `setup.sh` asks `Expose publicly with Tailscale Funnel? [y/N]`. It never exposes the server unless you answer yes. To do it yourself later:

```bash
sudo tailscale funnel --bg 8765
```

Your public URL is `https://<pi-name>.<tailnet>.ts.net`. Funnel must be enabled for your tailnet in the Tailscale admin console the first time. To turn it off:

```bash
sudo tailscale funnel --https=443 off
```

Behind Funnel the server sees the real client IP and HTTPS, so rate limits apply per visitor and session cookies are marked `Secure`. Forwarded headers are trusted only from localhost, so devices on your LAN can't spoof them.

## Password resets

There's no email and no admin page. If a friend forgets their password, run this on the Pi:

```bash
./run.sh reset-password <username>
```

It asks for the new password twice without echoing it. Their existing sessions are signed out.

## How the game works

- Five machines. Each has a hidden win chance and payout, set in `app/machines.json`. Machine 5 is the only one that pays back more than you bet ($1.155 per $1), and it also has the biggest swings.
- Each agent explores a random machine with probability epsilon and otherwise plays the machine with the best average so far. Epsilon starts at 0.50, decays by ×0.9995 per spin, and never drops below the exploration floor (0.05 unless you change it).
- The server ticks 1.15 times a second (times `GAME_SPEED`). Each tick, each agent plays 1 spin plus 0.5 per CPU level; fractions carry over to the next tick. Players start with $100 and $1 bets.
- When the bankroll can't cover a bet, the agents stop and the page offers a Reset button, which restores $100 and adds one to your reset count. Agents keep what they learned and upgrades are kept.

### Upgrade shop (Stage 1)

Upgrades are bought from the bankroll, so buying one leaves less for the agents to bet with. The next level of an upgrade costs `round(base × 1.15^level)`.

| Upgrade | Levels | Costs | Effect | Needs |
| --- | --- | --- | --- | --- |
| Power | 6 | $40 → $80 | Lets CPU go higher (CPU ≤ 2 + Power) | |
| CPU | 8 | $50 → $133 | +0.5 spins per tick per agent | Power, as above |
| Bet size | 8 | $60 → $160 | Bet $1.00 → $3.00 in $0.25 steps | |
| Second agent | 1 | $90 | A second agent plays in parallel and learns on its own | Power 3 |
| Exploration tuning | 1 | $50 | A slider for the exploration floor (0.01 to 0.30) | |

Everything costs $2,000 in total. A purchase is refused if it would leave less than 50 bets in the bankroll (the reserve rule: $50 at a $1 bet, $150 at $3), and each disabled Buy button says why. So with a fresh $100 you can only spend $50 at first, which makes it much less likely that a still-learning agent goes broke. **Stage 1 is cleared** when every upgrade is maxed; the game page shows your time and "Stage 2 coming soon".

### Active and away play

- You count as **active** while the server has seen a request from you in the last 2 minutes (an open game page polls every second). Active players' agents play at full speed, and the time counts as **play time**.
- When you're **away**, your agents keep playing at half speed, with real spins, so they keep learning.
- If the **server was down**, on start each player gets up to 8 hours of that downtime credited as away play, at expected value (agents don't learn from it, and cash never goes below zero).
- Next time you open the game page, a **welcome back** panel shows how long you were away, how many spins ran and what you made or lost.

### Leaderboard

Two tabs: **Lifetime profit**, and **Stage 1 time**: the fastest players to clear Stage 1, measured in play time, not wall-clock time.

### Upgrading from Phase 1

Pull the new code and re-run setup (or just restart the server). The database is migrated in place on start, and a backup of the old one is kept as `data/epsilon.db.v1.bak`. Accounts keep their cash, agent, learning curve and leaderboard standing.

```bash
git pull && ./setup.sh
```

## Development

```bash
.venv/bin/pytest
.venv/bin/python -m app.balance     # balance report: 100 seeds x 5,000 spins
.venv/bin/python -m app.pacing      # pacing bot: time to clear Stage 1 over 100 seeds
```

If you change `app/machines.json`, run the balance report; if you change `app/economy.json`, run the pacing bot. Both have tests with the targets, and the before/after numbers are in the appendices of [`docs/DESIGN.md`](docs/DESIGN.md).

Layout:

```
setup.sh, run.sh        setup and server control
gunicorn.conf.py        one worker (the tick loop thread must run once)
wsgi.py                 gunicorn entry point
app/
  __init__.py           app factory, security wiring, starts the tick thread
  config.py             settings from .env; game config
  machines.json         hidden machine odds, epsilon schedule
  db.py                 SQLite schema and migrations
  agents.py             Agent interface + EpsilonGreedyAgent
  game.py               spins, tick loop, away play, catch-up, reset
  balance.py            balance report across seeds
  shop.py               upgrade prices, rules and purchases
  pacing.py             pacing bot for Stage 1
  economy.json          tick rate, spins, bets and upgrades
  auth.py               signup / login / logout
  security.py           CSRF, rate limiting, proxy handling, headers
  routes.py             pages and /api
  cli.py                init-db, reset-password
  templates/, static/
tests/
docs/DESIGN.md
```

To run a dev server in the foreground: `.venv/bin/flask --app wsgi run --port 5000` (it reads `.env`; pick a free port).
