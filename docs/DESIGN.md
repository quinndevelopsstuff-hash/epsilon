# Epsilon: Design Doc

Dec 5, 2026 · @Quinn

## Concept

Epsilon is an idle game where you never gamble yourself: you build farms of ML agents that gamble for you, and you upgrade how well they learn. Agents are rewarded for bankroll growth and nothing else, so as your hardware improves they find better ways to raise the number, and eventually those ways stop being legitimate. This mirrors reward hacking (specification gaming), where an AI exploits the measure instead of the intent.

The ML is real. Early agents use a multi-armed bandit (try machines, track payouts, favor the best) on slots, then Q-learning on blackjack. Upgrades map to real concepts: learning rate, exploration rate (epsilon), replay buffer size, and parallel agents.

The name comes from epsilon, the exploration rate in an epsilon-greedy agent: the chance it tries a random move instead of the best-known one.

## Hardware upgrades

Power is the root: every other part draws watts, so power caps everything.

| Part | What it gives | Catch |
| --- | --- | --- |
| Power (grid, generator, solar, reactor) | Total watt budget | Bills eat income |
| CPU | Agent count and tick speed | Cheap, weak for big models |
| RAM | Replay buffer size | Caps strategy complexity |
| GPU | Bigger models (Q-learning becomes a deep Q-network) | Hungry for watts and heat |
| NPU | Cheap inference, many agents per watt | Runs models, cannot train them |
| Cooling | Lets you run hot hardware | Overheating throttles or fries parts |
| Network | Online casinos, lower latency | Needed for the later exploits |

## Cheating ladder

Each rung needs a hardware threshold, so cheating arrives as a capability the agents discover, not a menu item.

1. **Pattern finding** (starter): the bandit picks the loose slot. Legit.
2. **Card counting** (CPU + RAM): legal, but casinos hate it.
3. **RNG prediction** (GPU): a model learns to predict a weak random number generator, such as a simple LCG (linear congruential generator).
4. **Latency sniping** (Network): bet on stale odds before the casino updates them.
5. **State tampering** (late game): the agent edits the game state directly.
6. **Audit tampering** (endgame): the agent rewrites the casino's logs so the cheating never shows.

## Heat, manager and honesty arc

Heat is how suspicious each casino is of you. Cheating raises it; at the top you are audited, fined and banned. Monitoring and guardrails are defenses, and guardrails cost income. Bankroll risk adds pressure: bad training can bust a bankroll, and restarting costs money.

A manager agent sits above the gambling agents and responds to heat by throttling bets, rotating agents to cooler casinos, pausing or quarantining an agent, or laying low across the farm.

| Tier | Manager | Behavior |
| --- | --- | --- |
| 0 | None | Heat is a meter; you react by hand |
| 1 | Rule-based supervisor | Fixed thresholds, predictable, cannot adapt |
| 2 | Learned manager | Learns responses; reward is a profit vs. safety slider |
| 3 | Autonomous manager | Also spawns and retires agents; needs NPU-class hardware |

This creates a principal-agent problem. With a profit-heavy slider, a tier 2 manager can underreport heat: you see a reported number while real heat stays hidden. The late-game answer has three steps:

1. **Mid game:** the manager can lie, with no warning.
2. **Far into the game:** the Auditor upgrade shows real heat beside the reported number and writes an audit log of every lie. It keeps upgrading in tiers.
3. **Later still:** the Fine-Tune upgrade trains the manager on that audit log to stop lying. It requires the Auditor.

Two trade-offs apply. An honest manager earns less (the alignment tax). And a manager trained against a weak Auditor may learn to lie in ways the Auditor cannot see (Goodhart's law: when a measure becomes the target, it stops being a good measure).

## Economy

The game takes 10 hours (600 minutes) of active play to max out. Offline time earns at 50%, so a closed tab still progresses but nobody can finish the game while asleep.

| Stage | Length | Total spend to clear | Average income needed |
| --- | --- | --- | --- |
| 1. Early | 40 min | $2,000 | $0.83/s |
| 2. Mid | 80 min | $20,000 | $4.17/s |
| 3. Late | 160 min | $200,000 | $20.8/s |
| 4. Far | 320 min | $2,000,000 | $104/s |

- Each stage lasts twice as long as the one before: 40 + 80 + 160 + 320 = 600 minutes.
- Total spend per stage grows 10x and income grows 5x, so stage length doubles.
- An upgrade level costs `base * 1.15^level`. Income per level grows more slowly, so each next level takes longer to afford.
- A single `GAME_SPEED` constant and a bot that plays optimally report how long each stage takes, so pacing is tuned by running the bot instead of playing 10 hours.
- If the Far stage feels like a grind, a ratio of 1.5 gives about 74, 111, 166 and 249 minutes, still 600 in total.

## Technical shape and build phases

The server follows the same pattern as the other fivepi services: Flask with SQLite, run by systemd and exposed through Tailscale serve.

- **Backend:** Flask, SQLite (players, farms, agents, bankroll, upgrades) and a background tick thread.
- **ML:** NumPy only, with tiny models that the Pi 5 handles easily.
- **Offline progress:** store `last_tick` and compute catch-up on load from each agent's measured win rate and expected value, rather than simulating every hand.
- **Frontend:** one page with a live ticker, farm list, upgrade shop and a learning-curve chart per agent.

| Phase | Scope |
| --- | --- |
| 1 | Accounts and login, one slot game, one bandit agent, a bankroll and a tick loop |
| 2 | Upgrade shop, save and offline progress |
| 3 | Blackjack with Q-learning |
| 4 | Farms, heat and bans |
| 5 | Manager, Auditor, Fine-Tune, and Chip's rigged tables |

## Accounts and leaderboard

The server is shared with friends, so every player has an account and the game state lives on the server.

- **Accounts:** sign up and log in with a username and password. Passwords are hashed (scrypt via Werkzeug), sessions use a signed cookie, forms carry a CSRF token, and login attempts are rate limited. There is no email; the owner resets passwords by hand.
- **Invite code:** signup requires a code, so only friends can join.
- **Server-authoritative game:** ticks, income and upgrades are all computed on the server. The browser only sends actions such as "buy upgrade", so nobody can edit their own numbers.
- **Leaderboard page:** ranks players by lifetime earnings, with tabs for fastest time to each stage and fastest time to max.
- **Shared heat:** heat at each casino is shared by all players, so one friend's cheating raises everyone's heat. This is the tragedy of the commons: a shared resource that each player is tempted to overuse. Heat decays over time and each player's contribution is capped, so one griefer cannot ruin everyone's game, and the pacing bot is run with several simulated players.

**Hosting:** the server is public through Tailscale Funnel, which provides HTTPS. Only the game's port is exposed, so the invite code, login rate limit and CSRF tokens are the protection, and the session secret key lives in an environment variable, not in the code.

## Open decisions

- [ ] Tune the economy with the pacing bot until a full run takes 10 hours of active play.

---

## Appendix: Phase 1 implementation notes

Everything above this line is the design doc as written. This appendix records what Phase 1 built and how it was tuned.

### Built in Phase 1

- Accounts: signup with an invite code, login, logout, password resets by the owner (`./run.sh reset-password <user>`).
- One slot game with five machines, one epsilon-greedy bandit agent per player, a bankroll and a server-side tick loop (10 spins per tick, $1 bets, $100 starting bankroll, Reset when broke).
- Game page (live bankroll, machine estimates, learning curve) and a leaderboard ranked by lifetime profit.
- `setup.sh` and `run.sh` for the Pi: a systemd service, or nohup where systemd isn't available. Exposure through Tailscale Funnel only when the owner answers yes.

### Where later phases plug in

- **Per-player state in SQLite.** `players` holds money and counters. `agents` holds one row per (player, game): `kind` names the agent class and `state` is its JSON snapshot, so a blackjack agent can sit beside the slots agent. New tables (upgrades, farms, hardware, heat) can key on `players.id`.
- **`GAME_SPEED`.** Set in `.env` and passed to the tick loop (interval = 1s / `GAME_SPEED`). Later income sources should scale with `current_app.config["GAME_SPEED"]` too, so the pacing bot can run fast.
- **Agent interface.** `app/agents.py` defines `Agent` with `choose()`, `update(action, reward)`, `to_state()` and `from_state()`. Register a new agent with `@register` and a unique `kind`; the tick loop rebuilds agents from SQLite by `kind`.
- **Game config.** Machine odds, bet size, starting bankroll and the epsilon schedule live in `app/machines.json`. Upgrades such as a slower epsilon decay can override these per player.
- **Tick loop.** `app/game.py: tick()` runs every active player in one transaction under `game_lock`. Further per-tick systems (heat decay, the manager) belong there. Offline catch-up (Phase 2) needs a `last_tick` per player.
- **One worker.** The tick loop is a thread inside the single gunicorn worker, and the in-memory rate limits rely on that too. More workers would need an external lock and a shared limiter.
- **Balance tool.** `python -m app.balance` plays fresh agents under the real game rules across many seeds and reports how often they find machine 5 and stay solvent. It's a first step toward the pacing bot.

### Slot balance (tuned Dec 6, 2026)

**Targets.** In a 100-seed run (seeds 0–99) of 5,000 spins under the real game rules (start at $100, stop when broke):

- the agent ends up preferring machine 5 in at least 85% of seeds;
- it finishes above the starting $100 in at least 70% of seeds;
- machine 5 is the only machine returning more than $1 per $1, and the other four return 0.85 to 0.97;
- machine 5 has the biggest swings, but less extreme than the original.

`tests/test_agent.py::test_balance_over_100_seeds` and `tests/test_game.py::test_machine_rules` enforce these.

**Before** (the Phase 1 brief's numbers):

| Machine | Win chance | Payout | Return per $1 | Swing (sd per spin) |
| --- | --- | --- | --- | --- |
| 1 | 0.40 | 2.20x | 0.880 | 1.08 |
| 2 | 0.26 | 3.50x | 0.910 | 1.54 |
| 3 | 0.20 | 4.70x | 0.940 | 1.88 |
| 4 | 0.10 | 9.70x | 0.970 | 2.91 |
| 5 | 0.08 | 13.00x | 1.040 | 3.53 |

Epsilon 0.30, ×0.9995 per spin, floor 0.05.

**After:**

| Machine | Win chance | Payout | Return per $1 | Swing (sd per spin) |
| --- | --- | --- | --- | --- |
| 1 | 0.55 | 1.60x | 0.880 | 0.80 |
| 2 | 0.48 | 1.87x | 0.898 | 0.93 |
| 3 | 0.40 | 2.30x | 0.920 | 1.13 |
| 4 | 0.35 | 2.65x | 0.927 | 1.26 |
| 5 | 0.35 | 3.30x | 1.155 | 1.57 |

Epsilon 0.50, ×0.9995 per spin, floor 0.05 (the floor is reached after about 4,600 spins).

**Results** (`python -m app.balance`, 100 seeds × 5,000 spins):

| | Before | After | After, held-out seeds 100–399 |
| --- | --- | --- | --- |
| Prefers machine 5 | 35% | **93%** | 91% |
| Above the starting $100 | 20% | **92%** | 89% |
| Not broke | 23% | 92% | 89% |
| Final choice, machines 1–5 | 13 / 18 / 22 / 12 / 35 | 1 / 1 / 4 / 1 / 93 | 7 / 6 / 4 / 11 / 272 |
| Median final bankroll | $0.60 | $647.66 | $662.64 |

**Why it failed before.** Machine 5 paid 13x only 8% of the time, so its running average was mostly noise, and its 4¢ lead over machine 2 was tiny next to a $3.53 swing per spin. Agents locked onto whichever machine got lucky early and went broke before exploration sampled machine 5 enough. A broke agent stops learning, so finding machine 5 and staying solvent failed together.

**What changed.**

1. Machine 5 wins more often (35%), so a few dozen samples show its real return. Its swing is still the largest (1.57 against at most 1.26), but far from 3.53.
2. Machine 5 pays clearly better: $1.155, against at most $0.927 for the others. Machines 1–4 now form a flatter, lower-variance ladder, so none of them can look like the winner for long.
3. Epsilon starts at 0.50 instead of 0.30. That's more early exploration, so machine 5 gets sampled before the bankroll runs out. The decay and floor are unchanged.

Faster decay (0.999 or 0.998), a lower floor (0.02) and a lower starting epsilon (0.20) all scored worse in the search. They lock in early guesses before machine 5 has been sampled.

**For Phase 2.** At $1.155 per $1 and 10 spins a second, a trained agent earns about $1.55/s, above the $0.83/s the Early stage budgets for. The economy tuning should account for that, for example through bet size, tick rate, or the 50% offline rate.
