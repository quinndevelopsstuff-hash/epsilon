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

Everything costs $2,000 in total. A purchase is refused if it would leave less than 50 bets in the bankroll (the reserve rule: $50 at a $1 bet, $150 at $3), and each disabled Buy button says why. So with a fresh $100 you can only spend $50 at first, which makes it much less likely that a still-learning agent goes broke. **Stage 1 is cleared** when every upgrade is maxed; the game page shows your time and the Stage 2 shop opens.

### Blackjack

Bought with the **Blackjack table** in Stage 2. Each agent card then has a **Slots / Blackjack** switch. Every agent keeps a separate learned memory for each game, so switching back and forth loses nothing.

- **Rules** (`app/blackjack.json`): 4 decks, reshuffled after 80% of the shoe is dealt, dealer stands on soft 17 and peeks for blackjack, blackjack pays 3:2, double on your first two cards, no splits, no surrender, no insurance.
- **Pretrained start:** a new blackjack agent starts from a play table trained offline (`app/data/blackjack_pretrained.npz`, made by `python -m app.pretrain_blackjack`). It agrees with basic strategy on about 98% of decisions and loses about 0.8–1.0% per hand when it plays its best move, close to basic strategy itself. Its bet table starts empty.
- **How it keeps learning:** Q-learning over player total, dealer upcard and soft/hard, with hit, stand and double, from the hands it bets on. Blackjack has its own exploration: epsilon starts at 0.10, decays ×0.999 per hand and stops at 0.002 (`app/blackjack.json`; the Stage 1 slider only affects slots).
- **Card counting** (RAM 3+): the agent keeps the Hi-Lo count and learns, per true count, what a hand there earns. Each count starts at an estimate of −5% worth 1,000 hands. Where the estimate is above 0 it bets the most RAM allows; elsewhere it **sits out**: it watches the hand (no bet, no cash changes hands) and still learns from the outcome. A bet above 1× is never more than 5% of cash, so a lucky streak can't be lost on one hand.
- **RAM** sets the bet spread: the largest bet is 2× at RAM 3, then 4×, 6×, 8×, 10× and 12× at RAM 8. RAM 1–2 do nothing on their own (they lead to counting).
- **GPU** runs **practice hands**: after every real hand, 10 per GPU level simulated hands on a private shoe (no cash, no effect on the real shoe) train the bet table's estimates, so the agent finds the counts worth betting in a few thousand real hands instead of hundreds of thousands. They need the count (RAM 3).
- **The card** shows how close its play is to basic strategy, as a percentage. It also shows a grid of its hit/stand/double choices, an optional basic-strategy chart for comparison, and from RAM 3 the live count, the bet table (bet or "sit out" per count), the spread, and the practice and sat-out hands so far.
- **Slots limits from Stage 2:** **1 agent on slots** ("Slots are full (1 seat)" otherwise), and a slots bet never goes over $3. When Stage 2 opens, the second agent moves to blackjack (or waits for the table) and the page shows a one-time notice; its slots memory is kept. Bet size II raises only the blackjack bet unit.
- Blackjack plays 1 hand per slots spin. See the Phase 3 appendix of the design doc for the balance numbers.

### Upgrade shop (Stage 2)

Opens when Stage 1 is cleared. Same pricing and reserve rule, but the reserve is 50 blackjack bet units.

| Upgrade | Levels | Costs | Effect | Needs |
| --- | --- | --- | --- | --- |
| Blackjack table | 1 | $400 | Agents can play blackjack | Stage 1 cleared |
| Power II | 6 | $400 → $805 | Raises the GPU and Farm caps | Stage 1 cleared |
| RAM | 8 | $300 → $798 | Level 3 unlocks counting and the bet table; levels 3–8 allow bets up to 2/4/6/8/10/12× | Blackjack table |
| GPU | 8 | $350 → $931 | 10 practice hands per level after every real hand (with counting) | Blackjack table; GPU ≤ 2 + Power II |
| Farm slots | 4 | $500 → $760 | One more agent per level (up to 6). New agents start on slots if the seat is free, otherwise on blackjack, or wait for the table | Power II ≥ the level |
| Bet size II | 6 | $450 → $905 | Blackjack unit $3.00 + $1.00 × level | Bet size maxed |
| Retrain | 1 | $740 | A free button per agent and game: wipes what it learned at that game and resets epsilon (blackjack goes back to the pretrained table) | Stage 1 cleared |

Stage 2 costs $19,999 in total. **Stage 2 is cleared** when everything is maxed; the page then shows "Stage 3 coming soon".

### Active and away play

- You count as **active** while the server has seen a request from you in the last 2 minutes (an open game page polls every second). Active players' agents play at full speed, and the time counts as **play time**.
- When you're **away**, your agents keep playing at half speed, with real spins, so they keep learning.
- If the **server was down**, on start each player gets up to 8 hours of that downtime credited as away play, at expected value (agents don't learn from it, and cash never goes below zero).
- Next time you open the game page, a **welcome back** panel shows how long you were away, how many spins and hands ran and what you made or lost.
- Blackjack memories are kept in memory between ticks and saved to the database every 10 ticks and on shutdown, to spare the SD card. A crash can lose up to about 9 seconds of blackjack learning. The shoes (real and practice) aren't saved; after a restart, they start fresh.

### Leaderboard

Three tabs: **Lifetime profit**; **Stage 1 time**, the fastest players to clear Stage 1; and **Stage 2 time**, total play time at the moment Stage 2 was cleared, for players who cleared it. Times are play time, not wall-clock time.

### Upgrading from Phase 1 or 2

Pull the new code and re-run setup (or just restart the server). The database is migrated in place on start (now schema v4). A backup of the old one is kept as `data/epsilon.db.v1.bak`, `.v2.bak` or `.v3.bak`. Accounts keep their cash, upgrades, agents, learning curves and leaderboard standing. Stage 2 accounts with two agents on slots keep one there: the other moves to blackjack (or waits for the table), with a notice on the next visit.

```bash
git pull && ./setup.sh
```

## Development

```bash
.venv/bin/pytest
.venv/bin/python -m app.balance     # balance report: 100 seeds x 5,000 spins
.venv/bin/python -m app.pacing      # pacing bot: Stage 1 then Stage 2 over 100 seeds, plus the slots-only and RAM/GPU checks
.venv/bin/python -m app.pacing --search 20   # compare the candidate Stage 2 buying orders
.venv/bin/python -m app.blackjack_balance    # house edge, counting edge, learning speed, bet table by GPU
.venv/bin/python -m app.blackjack_balance --sweep   # both edges for every allowed rule setting
.venv/bin/python -m app.blackjack_balance --diagnose   # return and agreement after 0/1k/10k/100k/1M hands (--empty-start: no pretraining)
.venv/bin/python -m app.pretrain_blackjack   # retrain app/data/blackjack_pretrained.npz (fixed seed, about 30 s); rerun after changing the rules
```

If you change `app/machines.json`, run the balance report; if you change `app/economy.json` or `app/blackjack.json`, run the pacing bot and the blackjack balance tool. The pacing bot can also measure proposals without editing any file: `--slots-seats`, `--hands-per-spin`, `--bet2-base`, `--bet2-step`, `--double-after-hit`, `--ram-spread`, `--bj KEY=VALUE` (any `blackjack.json` setting, e.g. `--bj practice_per_gpu=0`), `--no-ram-gpu`, and `--oracle` (blackjack played perfectly from the start, as an upper bound). Both have tests with the targets, and the before/after numbers are in the appendices of [`docs/DESIGN.md`](docs/DESIGN.md).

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
  blackjack.py          shoe, hand rules, basic-strategy reference, Q-learning agent
  blackjack.json        blackjack rules and learning settings
  blackjack_balance.py  edges, learning speed and the play-table diagnosis
  pretrain_blackjack.py offline training of the starting play table
  data/blackjack_pretrained.npz  the pretrained play table (committed)
  game.py               spins and hands, seats, tick loop, away play, catch-up, reset, Retrain
  balance.py            balance report across seeds
  shop.py               upgrade prices, rules and purchases
  pacing.py             pacing bot for Stage 1 and Stage 2
  economy.json          tick rate, spins, bets, upgrades (Stage 1 and 2), slots limits
  auth.py               signup / login / logout
  security.py           CSRF, rate limiting, proxy handling, headers
  routes.py             pages and /api
  cli.py                init-db, reset-password
  templates/, static/
tests/
docs/DESIGN.md
```

To run a dev server in the foreground: `.venv/bin/flask --app wsgi run --port 5000` (it reads `.env`; pick a free port).
