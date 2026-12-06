# Epsilon

An idle game where ML agents gamble for you. Each player gets an epsilon-greedy bandit agent that plays five slot machines with hidden odds. Watch it learn which machine pays best, or go broke trying.

Phase 1 is a small Flask server built to run on a Raspberry Pi 5. See [`docs/DESIGN.md`](docs/DESIGN.md) for the full plan.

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
- Each player's agent explores a random machine with probability epsilon and otherwise plays the machine with the best average so far. Epsilon starts at 0.50, decays by ×0.9995 per spin, and never drops below 0.05.
- The server ticks once per second (divided by `GAME_SPEED`). Each tick, every agent plays 10 spins at $1. Players start with $100. When the bankroll can't cover a bet, the agent stops and the page offers a Reset button, which restores $100 and adds one to your reset count. The agent keeps what it learned.
- The leaderboard ranks players by lifetime profit.

## Development

```bash
.venv/bin/pytest
.venv/bin/python -m app.balance     # balance report: 100 seeds x 5,000 spins
```

If you change `app/machines.json`, run the balance report. The targets and before/after numbers are in [`docs/DESIGN.md`](docs/DESIGN.md#slot-balance-tuned-dec-6-2026).

Layout:

```
setup.sh, run.sh        setup and server control
gunicorn.conf.py        one worker (the tick loop thread must run once)
wsgi.py                 gunicorn entry point
app/
  __init__.py           app factory, security wiring, starts the tick thread
  config.py             settings from .env; game config
  machines.json         hidden machine odds
  db.py                 SQLite schema
  agents.py             Agent interface + EpsilonGreedyAgent
  game.py               spins, tick loop, reset
  balance.py            balance report across seeds
  auth.py               signup / login / logout
  security.py           CSRF, rate limiting, proxy handling, headers
  routes.py             pages and /api
  cli.py                init-db, reset-password
  templates/, static/
tests/
docs/DESIGN.md
```

To run a dev server in the foreground: `.venv/bin/flask --app wsgi run --port 5000` (it reads `.env`; pick a free port).
