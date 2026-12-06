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

## Appendix: implementation notes

Everything above this line is the design doc as written. This appendix records what each phase built and how it was tuned.

### Built in Phase 1

- Accounts: signup with an invite code, login, logout, password resets by the owner (`./run.sh reset-password <user>`).
- One slot game with five machines, one epsilon-greedy bandit agent per player, a bankroll and a server-side tick loop (10 spins per tick, $1 bets, $100 starting bankroll, Reset when broke).
- Game page (live bankroll, machine estimates, learning curve) and a leaderboard ranked by lifetime profit.
- `setup.sh` and `run.sh` for the Pi: a systemd service, or nohup where systemd isn't available. Exposure through Tailscale Funnel only when the owner answers yes.

### Where later phases plug in

- **Per-player state in SQLite, versioned.** `schema_version` holds the schema version, and `app/db.py` migrates older databases in place on start (backing them up first as `epsilon.db.vN.bak`). Add a new `_migrate_vN` for every schema change; never edit `SCHEMA_V1`. `players` holds money, counters and play time. `agents` holds one row per (player, game, slot), with `kind` naming the agent class and `state` its JSON snapshot. `upgrades` holds one row per (player, upgrade). New tables (farms, hardware, heat) can key on `players.id`.
- **`GAME_SPEED`.** Set in `.env`. The tick interval is `1 / (ticks_per_second x GAME_SPEED)` real seconds, while play time (`active_seconds`) counts game seconds, so stage times don't change with `GAME_SPEED`.
- **Agent interface.** `app/agents.py` defines `Agent` with `choose()`, `update(action, reward)`, `to_state()` and `from_state()`. Register a new agent with `@register` and a unique `kind`; the tick loop rebuilds agents from SQLite by `kind`.
- **Config.** Machine odds and the epsilon schedule live in `app/machines.json` (fixed since the Phase 1 tuning). The economy (tick rate, spins, bets, upgrades) lives in `app/economy.json`.
- **Pure game rules.** `game.advance()` (one player, one tick), `game.catch_up_player()` and the `shop` checks work on plain objects. `game.tick()` loads players from SQLite, calls them and saves the results, and the pacing bot calls the same functions without a database. Keep new rules (blackjack, heat) in that shape so the bot can pace later stages.
- **One worker.** The tick loop is a thread inside the single gunicorn worker. The in-memory rate limits and presence tracking rely on that too. More workers would need an external lock, a shared limiter and shared presence.
- **Balance and pacing tools.** `python -m app.balance` checks that fresh agents find machine 5. `python -m app.pacing` plays Stage 1 with the best-payback strategy and reports clear times; tests enforce both.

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

**For Phase 2.** At $1.155 per $1 and 10 spins a second, a trained agent earns about $1.55/s, above the $0.83/s the Early stage budgets for. Phase 2 fixed this by lowering the spin rate; see below.

## Appendix: Phase 2 (Stage 1 shop, active and away play, pacing)

### Built in Phase 2

- **Upgrade shop** for Stage 1, paid from the bankroll, with the reserve rule and requirements checked on the server in one SQLite transaction (`POST /api/buy`). Upgrades survive a Reset. Stage 1 is cleared when all five are maxed; the time is the player's `active_seconds` at that moment.
- **Second agent:** its own row in `agents` (slot 1), its own learning, epsilon and learning curve, sharing the player's cash.
- **Exploration slider** (`POST /api/explore`), 0.01 to 0.30, applied to both agents' floor from the next tick.
- **Active and away play.** A player is active if the server saw a request from them in the last 120 seconds. Active players play at full speed and earn `active_seconds`; away players' agents play at 50%, with a per-agent fractional spin credit, and still learn.
- **Downtime catch-up.** On start, each player's time since their last tick (capped at 8 hours) is applied as away time at expected value: spins = seconds x ticks/s x spins per tick x 0.5 per agent, profit = spins x bet x (true return of the agent's preferred machine - 1). Cash never drops below zero, and agents don't learn.
- **Welcome back panel:** away time, spins and profit (from away ticks plus catch-up), shown once on the next visit to the game page after at least a minute away.
- **Leaderboard tabs:** Lifetime profit, and Stage 1 time (fastest first, cleared players only, shown as minutes:seconds).
- **Schema v2 migration** of the Phase 1 database, run by `setup.sh` (through `init-db`) and on every server start.

### Stage 1 shop (as tuned)

Costs and the 1.15 growth are as specified: level n + 1 costs `round(base x 1.15^n)`. The CPU effect and the tick rate changed in tuning, and the reserve rule was raised to 50 bets (Dec 6, 2026); everything else is as specified.

| Upgrade | Levels | Costs per level | Total | Effect | Requirement |
| --- | --- | --- | --- | --- | --- |
| Power | 6 | $40, 46, 53, 61, 70, 80 | $350 | CPU can reach level 2 + Power | None |
| CPU | 8 | $50, 57, 66, 76, 87, 101, 116, 133 | $686 | **Spins per tick = 1 + 0.5 x CPU level** (1.15 to 5.75 spins a second per agent) | CPU level at most 2 + Power |
| Bet size | 8 | $60, 69, 79, 91, 105, 121, 139, 160 | $824 | Bet = $1.00 x (1 + 0.25 x level): $1.00 to $3.00 | None |
| Second agent | 1 | $90 | $90 | A second agent plays in parallel, sharing the cash | Power 3 |
| Exploration tuning | 1 | $50 | $50 | Slider for the exploration floor, 0.01 to 0.30 (default 0.05) | None |
| **Total** | | | **$2,000** | | |

Current values (`app/economy.json`):

| Setting | Phase 2 brief | First tuning | Now (Dec 6, 2026) |
| --- | --- | --- | --- |
| Tick rate | 1 tick a second | 0.9 ticks a second | **1.15 ticks a second** |
| Spins per tick | 3 + CPU level | 1 + 0.5 x CPU level | 1 + 0.5 x CPU level |
| Bet per level | $1.00 x (1 + 0.25 x level) | unchanged | unchanged |
| Reserve rule | 20 x current bet | 20 x current bet | **50 x current bet** |

Purchases are refused, in this order, when the upgrade is maxed, a requirement isn't met ("Needs Power N"), cash is short, or cash afterwards would be below 50 times the current bet. A new player with $100 can therefore spend only $50 at first: CPU 1 is the only affordable upgrade that keeps the reserve.

### Pacing bot report

`python -m app.pacing`: a new player at active-play speed through the real game code. The bot buys the upgrade with the best payback (expected extra income per dollar, with Power valued by what it unlocks) among those whose requirements are met. It waits for cash and the reserve rule rather than buying a worse upgrade sooner, sets the floor to 0.01 once it owns the slider, and presses Reset as soon as it goes broke. Its buying order is the same on every seed. `tests/test_pacing.py` fails if the median leaves 36-44 minutes, the 10th-90th percentile leaves 30-52, or more than half the runs use Reset.

| Settings | Seeds | Median (min) | p10-p90 (min) | Runs that used Reset | Resets per run: mean, max |
| --- | --- | --- | --- | --- | --- |
| Brief's starting guesses (1 tick/s, 3 + CPU spins, 20-bet reserve) | 0-99 | 15.5 | 13.3-19.2 | 93% | median 3, max 11 |
| First tuning (0.9 ticks/s, 1 + 0.5 x CPU, 20-bet reserve) | 0-99 | 41.1 | 34.3-49.1 | 95% | 2.8, 10 |
| | 100-399 | 40.3 | 33.5-49.8 | 94% | 3.5, 36 |
| **Now (1.15 ticks/s, 1 + 0.5 x CPU, 50-bet reserve)** | **0-99** | **39.9** | **33.9-48.4** | **35%** | **0.5, 3** |
| | **100-399** | **40.5** | **33.8-50.5** | **38%** | **0.7, 32** |

Target: median 36-44 minutes, 10th-90th percentile inside 30-52.

Current report, seeds 0-99:

```
ticks/s 1.15 | spins/tick per agent = 1 + 0.5 x CPU | bet = $1.00 + $0.25 x level

100 seeds, 100 cleared Stage 1 within 4 hours
time to clear Stage 1: median 39.9 min, p10 33.9, p90 48.4  (target: median 36-44, p10-p90 inside 30-52)
runs that used Reset: 35%  (resets per run: median 0, mean 0.5, max 3)

step  upgrade           minute  income after ($/s): expected  measured
   1  cpu 1                0.0                         0.25      0.10
   2  cpu 2                7.7                         0.33      0.23
   3  bet 1               12.6                         0.42      0.41
   4  bet 2               17.5                         0.50      0.53
   5  power 1             19.5                         0.50      0.55
   6  cpu 3               21.5                         0.63      0.69
   7  bet 3               23.1                         0.73      0.81
   8  power 2             25.0                         0.73      0.83
   9  power 3             26.1                         0.73      0.71
  10  second_agent 1      28.4                         1.46      0.91
  11  cpu 4               30.4                         1.75      1.30
  12  cpu 5               31.6                         2.04      1.83
  13  bet 4               32.8                         2.34      2.28
  14  bet 5               34.1                         2.63      2.98
  15  exploration 1       34.6                         2.77      2.68
  16  bet 6               35.4                         3.08      3.16
  17  power 4             36.0                         3.08      3.41
  18  cpu 6               36.6                         3.52      3.45
  19  bet 7               37.1                         3.87      4.30
  20  power 5             37.7                         3.87      4.33
  21  cpu 7               38.0                         4.36      4.67
  22  bet 8               38.9                         4.75      5.51
  23  power 6             39.3                         4.75      5.44
  24  cpu 8               39.9                         5.28       n/a
```

"Expected" is steady-state income once the agents have found machine 5. "Measured" is what the bot actually earned between that purchase and the next; it trails while an agent is still learning (most visibly after the second agent arrives) and can run ahead on lucky streaks. Average income over Stage 1 is about $0.84/s ($2,000 over 39.9 minutes), matching the design's $0.83/s.

**The slow tail.** A few runs take far longer than the rest. On seeds 100-399, 5 of 300 took over an hour, and seed 196 took 211 minutes with 32 resets. In those runs the first agent settles on the wrong machine and never recovers: seed 196's agent spent 7,000+ spins on machine 3, with its estimate for machine 5 stuck at $0.87 (true $1.155) after 319 tries. This is the roughly 7% of agents that don't find machine 5 within 5,000 spins (the Phase 1 balance tests allow up to 15%). It isn't caused by the reserve change: the same seed took 114 minutes with 36 resets at the old settings. It's slower now because Reset no longer tops it up as often. Such a player earns money only from exploration and the second agent until the second agent learns. A later upgrade could help them (for example, resetting an agent's memory), but nothing in Stage 1 does.

Other values tried in the first tuning, all at 100 seeds with a 20-bet reserve (median, p10-p90 in minutes): tick rate 0.4 with 3 + CPU spins: 38.7 (33.3-47.9). 1 + 0.5 x CPU at 1 tick/s: 37.0 (30.9-44.2). 1 + 0.45 x CPU at 1 tick/s: 38.7 (33.0-48.7). 0.8 + 0.5 x CPU: 40.3 (32.1-49.8). 1 + 0.75 x CPU: 28.5 (23.7-35.5). 1 + CPU: 24.0 (18.7-28.8).

### Resolved: Reset was free money (Dec 6, 2026)

With a 20-bet reserve the bot went broke and pressed Reset in 95 of 100 runs (median 3 times, about $300 of free cash, 15% of Stage 1's spend). The reserve let it spend down to $20 while its first agent was still exploring, a run of losses emptied the bankroll, and Reset restored $100 for free. So spending to the reserve and resetting was the fastest way through Stage 1, and a player who avoided busting was slower than the bot.

What a stricter reserve does (100 seeds, everything else as in the first tuning):

| Change | Median | p10-p90 | Runs that used Reset | Resets per run (mean) |
| --- | --- | --- | --- | --- |
| None (20 bets, 0.9 ticks/s) | 41.1 | 34.3-49.1 | 95% | 2.8 |
| Reserve 50 bets | 51.0 | 43.3-61.8 | 35% | 0.5 |
| Reserve 80 bets | 59.7 | 49.3-83.0 | 11% | 0.1 |
| **Reserve 50 bets and 1.15 ticks/s (adopted)** | **39.9** | **33.9-48.4** | **35%** | **0.5** |

The reserve is now 50 bets and the tick rate 1.15 a second. Resets still happen in about a third of runs, almost all once or twice early on, while the first agent is learning; the pacing numbers include them. If they should go further, the options are making Reset cost something (for example restore $50, or a cooldown) or counting resets on the Stage 1 leaderboard.
