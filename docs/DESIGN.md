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

## Appendix: Phase 3 (blackjack, Q-learning, Stage 2 shop)

### Built in Phase 3

- *(Changed in the follow-ups below: new agents start from a pretrained play table, with their own epsilon (now 0.10 / floor 0.002), alpha floor 0.0005 and a 1,000-hand bet prior; replay was replaced by GPU practice hands, RAM sets the bet spread, slots have 1 seat.)*
- **Blackjack** (`app/blackjack.py`, rules in `app/blackjack.json`): 4 decks, reshuffle at 80% penetration, dealer stands on soft 17, blackjack pays 3:2, dealer peeks, double on the first two cards only, no splits, surrender or insurance. A hand that reaches 21 stands by itself. NumPy RNG, Hi-Lo running count kept by the shoe, true count = running count / decks left, truncated toward zero.
- **Q-learning agent** (`BlackjackAgent`, kind `q_blackjack`). Play table: 18 totals (4-21) x 10 upcards (2-11) x soft flag, actions hit/stand/double, reward = profit per bet, update `Q += alpha * (r + max Q(s') - Q)` with no discount (double is not a next action). Epsilon-greedy with the same schedule and floor slider as slots. The agent never reads the basic-strategy chart; a test replaces the chart with a failure and trains the agent.
  - **Alpha schedule:** per (state, action), `alpha = alpha_start / (1 + alpha_decay x visits)`, starting at 0.10 and floored at 0.002. A single global decay (the brief's first suggestion, floor 0.01) plateaued around 82% agreement: rare actions got too few updates before alpha had decayed, and replay at a high alpha locked in bad early estimates.
  - **Optimistic start:** every Q value starts at 1.0, so each action gets tried in each state before the table settles.
  - **Experience replay:** buffer of 500 + 1,000 x RAM transitions (in memory only); each hand runs 1 + GPU extra updates of `replay_batch` (2) samples, each scaled by `replay_weight / batch` so replay sharpens rather than dominates.
  - **Bet table** (from RAM 3): one estimate per true-count bucket (<=-2, -1, 0, 1, 2, 3, >=4) of profit per unit, shrunk toward a prior of -5% worth 100 hands. The greedy choice is the largest multiplier (8x) when the estimate is positive, otherwise 1x. Multipliers are not explored: random 8x bets in negative counts lost far more than the count gains.
  - Bet = unit x multiplier, clipped to cash; a double needs cash for a second bet. Unit = $3.00 + $0.25 x Bet size II level. Once Stage 1 is cleared the reserve rule is 50 x the blackjack unit.
- **Seats.** A new `seats` table maps each agent seat to a game. Each agent keeps a separate memory per game (`agents` rows keyed by player, slot and game), so moving an agent from slots to blackjack and back resumes both. Slots allow at most 2 seats ("Slots are full (2 seats)") and bets of at most $3. Farm agents start on slots if a seat is free, otherwise blackjack, otherwise they wait for the table.
- **Memory cache.** Blackjack agents live in an in-memory `MemoryCache` (replay buffer and shoe never touch SQLite). The Q-table and bet table are written every 10 ticks, on shutdown (atexit) and when the tick loop stops.
- **Stage 2 shop** (below), the game selector on each agent card with the refusal reason, the blackjack card (agreement, learned play grid, basic chart to compare after the table is bought, bet table with hands and estimates per count), Retrain buttons, a "Stage 2 time" leaderboard tab and a Hands column. Stage 2 clear shows "Stage 3 coming soon".
- **Schema v3** migration (backup first): `seats`, plus `players.stage2_seconds`, `hands` and `away_hands`. Phase 1 and Phase 2 databases migrate in place.
- **Balance tool** `python -m app.blackjack_balance` and the pacing bot's Stage 2 mode (`python -m app.pacing`, `--search`, proposal flags).

### Stage 2 shop (as shipped)

Prices are as specified; level n + 1 costs `round(base x 1.15^n)`.

| Upgrade | Levels | Costs per level | Total | Effect | Requirement |
| --- | --- | --- | --- | --- | --- |
| Blackjack table | 1 | $400 | $400 | Agents can play blackjack | Stage 1 cleared |
| Power II | 6 | $400, 460, 529, 608, 700, 805 | $3,502 | GPU can reach 2 + level; Farm slots up to level | Stage 1 cleared |
| RAM | 8 | $300, 345, 397, 456, 525, 603, 694, 798 | $4,118 | Replay buffer 500 + 1,000 x level; card counting (bet table) from 3 | Blackjack table |
| GPU | 8 | $350, 402, 463, 532, 612, 704, 810, 931 | $4,804 | 1 + level replay updates per hand | Blackjack table; level <= 2 + Power II |
| Farm slots | 4 | $500, 575, 661, 760 | $2,496 | One more agent each (up to 6) | Power II >= level |
| Bet size II | 6 | $450, 518, 595, 684, 787, 905 | $3,939 | Blackjack unit $3.00 + $0.25 x level ($4.50 at max) | Bet size maxed |
| Retrain | 1 | $740 | $740 | Retrain button: wipe an agent's memory for its current game | Stage 1 cleared |
| **Total** | | | **$19,999** | | |

Tuned blackjack values (`app/blackjack.json`): 4 decks and 80% penetration (the best house edge allowed), stands on soft 17, 0.5 hands per slots spin, alpha 0.10 / decay 0.1 per visit / floor 0.002, Q start 1.0, replay batch 2, multipliers 1/2/4/8x, Bet size II step 25 cents.

### Report 1: blackjack balance

`python -m app.blackjack_balance --proposal` (2,000,000 hands per rule set, 20 seeds per level):

```
4 decks, reshuffle at 80%, dealer stands on soft 17, blackjack pays 1.5:1, double on the first two cards, no splits, no surrender, no insurance
basic strategy, flat bet, 2,000,000 hands: player -0.915% of the amount bet (+-0.08%; per unit incl. doubles -0.835%)  target -0.8% to -0.3%: MISS
Hi-Lo, spread 1/2/4/8x: player -0.009% of the amount wagered  target +0.3% to +1.5%: MISS
edge by true count:   ≤-2: -2.88%  -1: -1.58%  0: -0.88%  1: -0.17%  2: +0.65%  3: +1.56%  ≥4: +1.14%
share of hands:       ≤-2: 20.4%  -1: 11.5%  0: 37.9%  1: 10.9%  2: 6.9%  3: 4.3%  ≥4: 8.2%

proposal: ... double on the first two cards or after a hit ...
basic strategy, flat bet, 2,000,000 hands: player -0.672% of the amount bet  target -0.8% to -0.3%: PASS
Hi-Lo, spread 1/2/4/8x: player +0.246% of the amount wagered  target +0.3% to +1.5%: MISS

learning speed (epsilon floor 0.05, median over seeds; checkpoints every 2,000 hands up to 300,000)
RAM GPU  replay  hands to 90% agreement     agreement at 10k / 20k / 50k / end   hands to >=4x at TC 3 and 4+
  0   0     500    168,000 (19/20 seeds)   0.746 / 0.799 / 0.845 / 0.910       n/a (bet table needs RAM 3)
  4   4   4,500    139,000 (20/20 seeds)   0.755 / 0.800 / 0.854 / 0.915       never (0/20 seeds)
  8   8   8,500    143,000 (20/20 seeds)   0.772 / 0.810 / 0.853 / 0.907       never (0/20 seeds)

bet table alone (play fixed at basic strategy, so only the bet table learns):
RAM GPU  hands to >=4x at TC 3 and 4+
  4   4    175,000 (19/20 seeds)
```

- **House edge: MISS under every allowed rule.** No setting in the allowed space (4-8 decks, 65-80%, S17/H17) reaches -0.8%. A 12-million-hand sweep found the best at 4 decks, 80%, S17: -0.92% flat and +0.14% with the counting spread (the 2M-hand run above reads -0.01%; the counting figure's standard error at 2M hands is about 0.15%). An exact infinite-deck calculation of these rules gives -1.09%, which confirms the engine: with no splits the player loses about 0.5% more than the textbook game, and nothing allowed wins that back. `tests/test_blackjack_balance.py` keeps this as a strict expected failure.
- **Proposal: allow doubling after a hit** (`double_after_hit`, measured only): -0.67% flat, inside the target, and +0.25% to +0.38% counting (2M and 12M hands), at or just under +0.3%.
- **Learning speed.** 90% agreement takes a median of 139,000-168,000 hands; RAM and GPU make no measurable difference (replay re-uses the same noisy outcomes, so it adds little information). Agreement is about 80% at 20,000 hands. The bet table never learns to bet up while the agent is still learning to play: its own play loses more than the count gains, so every bucket's estimate stays negative. With play fixed at basic strategy it bets 8x at counts 3 and 4+ after a median of 175,000 hands.

### Report 2: Stage 2 pacing

The bot plays Stage 1 exactly as before, then follows a fixed Stage 2 buying order, waiting for cash and the reserve. It presses Reset when broke, retrains a slots agent stuck on the wrong machine after 2,000 spins (once it owns Retrain), and puts each new agent on slots if a seat is free, otherwise blackjack. Stage 2 time is measured from the Stage 1 clear. `--search N` tries seven candidate orders:

| Order (16 seeds, shipped settings) | Median (p10-p90), min |
| --- | --- |
| Farm last | 98.4 (91.7-105.7) |
| **Retrain first, farm last (default)** | **100.0 (92.0-107.8)** |
| Retrain first, table and farm last | 142.3 (129.6-154.2) |
| Cheapest first | 143.2 (135.6-154.0) |
| Retrain first, then cheapest | 145.4 (134.8-155.4) |
| Blackjack early (table, Power II, farm) | 151.8 (141.4-158.9) |
| Blackjack early with counting (table, farm, RAM 3) | 141.6 (129.2-151.2) |

All orders reset in 100% of runs.

"Farm last" and "retrain first, farm last" are within noise of each other; the default buys Retrain first because it also rescues stuck slots agents. Every fast order delays farm agents (the only thing that puts agents on blackjack) to the very end, because blackjack agents lose money while they learn.

100 seeds, default order:

```
Stage 2 buying order (retrain first, farm last): retrain, blackjack, ram, ram, gpu, ram, power2, gpu, bet2, ram, power2, gpu, bet2, ram, power2, gpu, bet2, ram, power2, gpu, bet2, ram, power2, gpu, bet2, ram, power2, gpu, bet2, gpu, farm, farm, farm, farm
100 seeds, 100 cleared Stage 2 within 4 hours of the Stage 1 clear
time to clear Stage 2 (from the Stage 1 clear): median 100.0 min, p10 91.8, p90 108.9  (target: median 72-88, p10-p90 inside 60-105)
runs that used Reset in Stage 2: 100%  (resets per run: median 21, mean 21.1, max 40)
profit in Stage 2, median per run: slots $31,604, blackjack $-13,722; stuck slots agents retrained: 2
blackjack agents 40 min into Stage 2: none playing yet

step  upgrade        minute  income after ($/s, measured)
   1  retrain 1         2.4    5.34
   2  blackjack 1       3.7    5.20
   3  ram 1             4.8    5.73
   6  ram 3             8.2    5.15
   7  power2 1          9.7    5.38
   9  bet2 1           12.4    5.88
  15  power2 3         21.7    5.69
  21  bet2 4           33.5    5.30
  24  gpu 6            40.2    5.10
  27  power2 6         47.8    5.13
  29  bet2 6           53.4    5.03
  30  gpu 8            56.5    5.68
  31  farm 1           57.9    1.41
  32  farm 2           64.7   -0.12
  33  farm 3           80.9   -0.37
  34  farm 4          100.0     n/a
```

(Full 34-step table: `python -m app.pacing`.) Stage 1 is unchanged: median 39.9 minutes (33.9-48.4), Reset in 35% of runs.

**Result: MISS.** Median 100.0 against 72-88, p90 108.9 against 105, and every run resets (target: at most half). Until the farm, income is the two slots agents at $3 bets, about $5.3/s. Each farm agent then plays blackjack while it learns, at a loss, and income drops to zero or below; the bot goes broke repeatedly and Reset is what carries it to the clear.

Tunables tried (16 seeds, default order): hands per spin 0.5 with a 25-cent step ≈ 102 minutes (shipped); 0.5 with a 50-cent step 115; 1.0 with a 25-cent step 116. A faster or larger blackjack bet makes the learning losses bigger. Multipliers above 8x are never used, since the bet table never turns positive in time.

**The brief's arithmetic, measured.** The brief estimated $5.35/s and about 62 minutes for $20,000. Measured slots income at the start of Stage 2 is $5.34/s, and the slots-only run clears in 64.5 minutes. The estimate holds for slots alone; blackjack only subtracts.

**Agreement at 40 minutes into Stage 2.** With the default order no agent is playing blackjack at 40 minutes (target: median at least 80%). With the "blackjack early with counting" order, which puts agents on blackjack from minute 11, the median over 278 agents is 67.9% (p10 53.0%, p90 73.2%) after a median 3,450 hands, and that order takes 139.1 minutes. At 0.5 hands per spin an agent plays about 5,800 hands an hour, but it needs about 20,000 hands to reach 80%, so the target can't be met within the brief's fixed tick rate and spin rules.

### Report 3: necessity check

Same buying order, blackjack never played (extra agents wait):

```
time to clear Stage 2 (from the Stage 1 clear): median 64.5 min, p10 61.5, p90 67.9
runs that used Reset in Stage 2: 2%
slots only / normal median: 0.65x  (target: >= 1.5x, or no clear within 4 hours): MISS
```

Blackjack is not needed: never using it is 35 minutes faster. With two slots seats at $3 bets, slots alone earn the $20,000 in about an hour, and blackjack adds only losses while it learns. `tests/test_pacing.py` keeps the Stage 2 target and the necessity check as strict expected failures, and asserts the measured numbers (Stage 2 median 90-110, slots-only 60-70 at $5.0-5.7/s) so a change is noticed.

### Proposals (measured only; nothing fixed was changed)

Pacing with these flags (12 seeds, best order per row):

| Change | Stage 2 median (p10-p90) | Reset | Slots-only | Verdict |
| --- | --- | --- | --- | --- |
| Shipped | 100.0 (91.8-108.9) | 100% | 64.5 | too slow, not needed |
| 1 slots seat, learning agents | never clears | 100% | | blackjack can't carry it |
| 1 slots seat + double after hit + 1.0 hands/spin | never clears | 100% | | |
| ... + Bet size II $0.50 base, $1.00 step | never clears | 100% | | |
| 1 slots seat + oracle* | 100.7 (95.4-107.4) | 100% | | |
| **1 slots seat + oracle* + double after hit + 1.0 hands/spin** | **78.0 (68.1-85.9)** | 100% | 129.8 (1.66x) | **on target, blackjack needed** |
| 2 slots seats + oracle* + double after hit + 1.0 hands/spin | 53.9-63.3 | 25-100% | 64.5 | too fast, not needed |

\* Oracle (`--oracle`): blackjack agents play basic strategy and the reference spread from their first hand. It is the upper bound of what any learning method could reach.

What breaks Stage 2 is the dollar cost and slowness of learning blackjack: about 20,000 hands to reach 80% and 175,000+ before the bet table bets up, while every hand is played for real money. The target is reachable only if all of these change:

1. **Slots limited to 1 seat** (fixed value: needs your decision). With 2 seats slots alone clear in about an hour and blackjack is never needed; with 1 seat slots alone take 129.8 minutes (12 seeds), which passes the necessity check against the 78-minute proposal.
2. **Double after a hit** (a rule outside the allowed set). It brings the house edge inside -0.8% to -0.3% and the counting edge to about +0.3%.
3. **1.0 hands per slots spin** (allowed).
4. **A much faster or cheaper learning mechanism**, for example one shared blackjack memory per player (all agents learn into one table), counterfactual updates (after a hand, update every action whose outcome is known from the cards dealt), or free practice hands at the table that cost nothing. The oracle bound shows that with learning this fast, the median is about 78 minutes. Even then every run resets, so Reset would also need a cost (see Phase 2).

### Follow-up: pretrained blackjack agents (Dec 6, 2026)

Blackjack agents learned too slowly and looked bad. This follow-up diagnosed the play table, gave new agents a pretrained starting table, and re-ran the balance tool and the pacing bot. The numbers above are the "before"; this section has the "after".

#### Step 1: diagnosis (before)

`python -m app.blackjack_balance --diagnose --empty-start`. 20 seeds per GPU level, RAM 0 (flat bets), the old start: empty table with every Q value 1.0, epsilon 0.50 x 0.9995 per hand, floor 0.05. At each checkpoint the frozen table plays 400,000 evaluation hands on the same shoes for every agent: **greedy** = always its best action; **live** = with the agent's current epsilon, as it plays in the game. Basic strategy on the same shoes: -0.86% greedy, -2.87% with 5% random decisions. Live agreement is the chance an epsilon-greedy decision matches the chart.

| GPU | Hands | Epsilon | Return greedy | Return live | Agreement greedy | Agreement live |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 1k | 0.30 | -21.3% | -27.5% | 58.7% | 52.5% |
| 0 | 10k | 0.05 | -7.3% | -9.2% | 73.9% | 72.1% |
| 0 | 100k | 0.05 | -2.7% | -4.8% | 87.2% | 84.8% |
| 0 | 1M | 0.05 | -1.6% | -3.8% | 92.1% | 89.4% |
| 4 | 1k | 0.30 | -20.6% | -27.1% | 58.4% | 52.2% |
| 4 | 10k | 0.05 | -6.9% | -8.7% | 75.5% | 73.6% |
| 4 | 100k | 0.05 | -2.7% | -4.9% | 86.8% | 84.4% |
| 4 | 1M | 0.05 | -1.5% | -3.6% | 92.7% | 90.0% |
| 8 | 1k | 0.30 | -20.4% | -27.0% | 58.3% | 52.2% |
| 8 | 10k | 0.05 | -7.0% | -8.9% | 76.5% | 74.6% |
| 8 | 100k | 0.05 | -2.5% | -4.7% | 87.7% | 85.2% |
| 8 | 1M | 0.05 | -1.5% | -3.7% | 92.7% | 90.0% |

- The first few thousand hands lose 20-27% of every bet: the optimistic start makes doubling look best everywhere until tried, and epsilon is still about 0.3. A Stage 2 agent plays only about 5,800 hands an hour, so this is most of what a player sees.
- The 0.05 floor costs about 2 points of return per hand, permanently.
- GPU makes no measurable difference (replay reuses the same noisy outcomes).
- Even after 1M hands, greedy play is 0.6 points behind basic strategy.

#### Step 2: the pretrained table

`python -m app.pretrain_blackjack` trains the play table offline with the agent's own Q-learning update and hands. Settings for offline use: fixed seed 20261206, behaviour epsilon 0.3, Q start 0, alpha = 0.1 / (1 + 0.1 x visits) with no 0.002 floor (so it settles instead of drifting), no replay, no bet table. Every 100,000 hands it measures the greedy table on 1,000,000 fixed evaluation hands. It stops at the first checkpoint whose greedy return is between -1.0% and -0.5% and is confirmed on 2,000,000 independent hands, then saves `app/data/blackjack_pretrained.npz` (Q values, visit counts, metadata including the rules it was trained for; 9 KB, committed). The game refuses a table trained for other rules.

**The stop rule changed from the request.** The request asked for about 85% agreement and a greedy return between -1.0% and -0.5%. Those two can't hold together. From exact (infinite-deck) action values: even if the 15% of disagreement fell only on the cheapest mistakes (16 vs 10, 12 vs 4, 13 vs 2, 12 vs 3-6 and similar), it would cost about 0.35% per decision, or 0.45% per hand at 1.28 decisions a hand. So 85% agreement means -1.3% at best. In real training runs, 85% came with -2% to -4%. -1.0% needs at least about 91% agreement, and about 94-97% in practice. The return rule was chosen (agents should play nearly as well as basic strategy from the start).

Result: **1,200,000 hands, greedy return -0.92% (confirmation -0.98%), agreement 94.3%.** On an evaluation set the pretrainer never saw: -0.97%. Basic strategy: -0.86% on the same shoes, -0.915% over 2,000,000 hands.

In the game:
- New blackjack agents and Retrain for blackjack start from this table (Q values and visit counts). The bet table starts empty. Slots are unchanged.
- Blackjack has its own exploration (`app/blackjack.json`): epsilon 0.10, x0.9995 per hand, floor 0.02. The Stage 1 slider now sets only the slots floor.
- Alpha floor 0.002 -> **0.0005** (tunable). With pretrained visit counts every update is at the floor; at 0.002 the noise pulled the table down to about 92-93% agreement (greedy -0.97% -> -1.18% after 10k hands, -1.37% after 1M). At 0.0005 it holds.
- Bet table prior 100 -> **1,000 hands** (the cautious prior is part of the bet-table design, not a brief value). With 100, a few lucky hands switched a bucket to 8x bets at random counts and 81% of pacing runs went broke and reset; with 1,000, 7% do.

After, pretrained start (`python -m app.blackjack_balance --diagnose`; 20 seeds, same evaluation shoes):

| GPU | Hands | Epsilon | Return greedy | Return live | Agreement greedy | Agreement live |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | 0 | 0.10 | -0.97% | -5.46% | 94.3% | 88.7% |
| 0 | 1k | 0.061 | -0.98% | -3.68% | 94.4% | 90.9% |
| 0 | 10k | 0.02 | -1.00% | -1.88% | 95.3% | 94.2% |
| 0 | 100k | 0.02 | -1.11% | -1.96% | 95.3% | 94.1% |
| 0 | 1M | 0.02 | -1.15% | -2.03% | 95.4% | 94.2% |
| 4 | 0 | 0.10 | -0.97% | -5.46% | 94.3% | 88.7% |
| 4 | 1k | 0.061 | -0.98% | -3.70% | 94.2% | 90.8% |
| 4 | 10k | 0.02 | -1.00% | -1.86% | 94.9% | 93.8% |
| 4 | 100k | 0.02 | -1.10% | -1.98% | 95.2% | 94.1% |
| 4 | 1M | 0.02 | -1.15% | -2.02% | 94.7% | 93.6% |
| 8 | 0 | 0.10 | -0.97% | -5.46% | 94.3% | 88.7% |
| 8 | 1k | 0.061 | -0.98% | -3.68% | 94.2% | 90.8% |
| 8 | 10k | 0.02 | -1.00% | -1.86% | 94.5% | 93.4% |
| 8 | 100k | 0.02 | -1.08% | -1.95% | 95.6% | 94.5% |
| 8 | 1M | 0.02 | -1.14% | -2.02% | 95.2% | 94.0% |

At 1,000 hands an agent now loses 3.7% a hand live instead of 27.5%, and about 1.9% once epsilon reaches its floor (-0.97% of that is the game, the rest is exploration). Its play no longer visibly improves: what is left to learn is the bet table.

#### Step 3: balance and pacing (after)

Balance tool (`python -m app.blackjack_balance`): the edges don't depend on the agent and are unchanged (-0.915% flat, -0.009% counting over 2,000,000 hands; both still MISS). The from-scratch learning figures are now reference only: 90% agreement after a median 158,000-201,000 hands (12-17 of 20 seeds within 300,000; before: 139,000-168,000), slower because of the lower alpha floor. The bet table alone (play fixed at basic strategy) bets 4x or more at true counts 3 and 4+ after a median 510,000 hands (18 of 20 seeds within 1M; before: 175,000), slower because of the stronger prior.

Pacing, 100 seeds, default order (retrain first, farm last), shipped values:

| | Before (empty start) | After (pretrained) | Target |
| --- | --- | --- | --- |
| Stage 1 median (p10-p90) | 39.9 (33.9-48.4) | 39.9 (33.9-48.4) | unchanged |
| Stage 2 median (p10-p90) | 100.0 (91.8-108.9) | **66.1 (63.2-70.5)** | 72-88 (60-105) |
| Runs that reset in Stage 2 | 100% (median 21 resets) | **7%** (median 0) | at most half |
| Blackjack profit in Stage 2, median | -$13,722 | **-$615** | |
| Slots only (necessity check) | 64.5 (0.65x) | 64.5 (0.98x) | >= 1.5x |
| RAM/GPU bought but without effect | not measured | **66.3 (1.00x)** | >= 1.1x slower |

Tunables tried with pretrained agents (16 seeds; with RAM/GPU effects / without): hands per spin 0.5 or 1.0 with a Bet size II step of 25, 50 or 100 cents: 66.1-69.6 / 65.9-74.6. Blackjack epsilon floor 0.05: 66.7 / 66.2; 0.10: 67.3 / 66.1. Hands per spin 1.0 + step 100 + floor 0.05: 68.3 / 73.2; + floor 0.10: 68.6 / 180 (blackjack loses faster than slots earn; a cliff, not a tuning); + floor 0.20: no clear. Bet prior 300: 65.8 (19% reset); 1,000 or 3,000: 66.8 (6%).

**Both targets: MISS, and no allowed value reaches them.**

- **Stage 2 median 72-88.** With 2 slots seats, slots alone clear in 64.5 minutes, and every fast buying order puts Farm (the only way agents reach blackjack) last. Blackjack can only add time by losing money. Before, it lost $13.7k (100 minutes); pretrained agents lose about $600 (66 minutes). The only allowed way back to 72 is making agents lose more on purpose (more exploration, bigger bets), which is the opposite of the goal and tips into bankrupt runs.
- **RAM and GPU >= 10%.** GPU only adds replay updates to the play table, which pretraining already brought near basic strategy (and GPU didn't speed learning before either; step 1). RAM 3's counting needs the bet table, which starts empty and needs hundreds of thousands of hands to find the count's edge (the outcome of a hand has a standard deviation of about 1.15 bets against an edge of about 1.5% at high counts). A Stage 2 agent plays a few thousand. Even a perfectly known bet table is worth only about $0.02 a hand at these rules with 2% exploration: about $0.23/s for four farm agents against $5.3/s from slots, and only during the last few minutes, since Farm comes last. That is well under 1% of Stage 2.

`tests/test_pacing.py` asserts the measured values (Stage 2 median 62-72, reset in at most half of runs, RAM/GPU within 10% either way) and keeps both targets as strict expected failures: `test_stage2_pacing_target` and `test_ram_and_gpu_still_matter`.

#### Proposal

With a known bet table (the pacing bot's `--oracle`: basic play and the reference Hi-Lo spread from the first hand), 12 seeds:

| Settings | Best order: median (p10-p90) | Without RAM/GPU effects |
| --- | --- | --- |
| 1 slots seat, 1.0 hands/spin, bets 1/2/4/8x | cheapest first 84.2 (74.0-96.0); counting early 85.9 (73.8-97.4) | 136-183 |
| 1 slots seat, 1.0 hands/spin, bets 1/2/4/12x | cheapest first 64.2; counting early 66.8 | 136-183 |

With 1 slots seat, slots alone take 129.8 minutes, so blackjack is necessary; with counting it earns; without RAM's counting it loses and Stage 2 takes twice as long. That meets all three targets (72-88, necessity, RAM/GPU >= 10%), but needs two changes outside the allowed values:

1. **Slots limited to 1 seat** (a fixed value).
2. **A bet table that learns within Stage 2.** For example, GPU runs practice hands: each GPU level simulates k free hands from the current shoe per real hand and updates the bet table (and the play table) from them. That is new information, unlike replay, so it would make GPU matter directly. Pretraining the bet table too would also work, but then RAM would only unlock it.

Every oracle run still resets at least once (8x bets on a small bankroll), so a Reset cost from Phase 2 is still open.

### Follow-up: one slots seat, GPU practice hands, RAM spread, cautious bets (Dec 6, 2026)

Three changes asked for by the owner, plus one owner decision made along the way (cautious betting, below).

**1. One slots seat from Stage 2.** `slots_seats` is 1. When the last Stage 1 upgrade is bought, any agent beyond the first on slots moves to blackjack, or waits (idle) if the table isn't owned yet; its slots memory is kept. The player gets a one-time notice ("Stage 2 is open: slots now have 1 seat, so Agent 2 moved to blackjack[; it waits until you buy the Blackjack table]"), stored in `players.notice` (schema v4) and shown once by `/api/state`. The same rule runs on startup for accounts saved by an older version.

**2. GPU practice hands replace replay.** Replay re-used old hands, which tells a tabular Q-learner nothing new, and the play table is pretrained anyway. Now, with counting (RAM 3+), each GPU level runs `practice_per_gpu` (10) free practice hands after every real hand. They are dealt from the agent's own practice shoe (no cash, the real shoe is untouched), played with the agent's play table at its exploration floor, and update only the bet table's per-count estimates. Bet table from a pretrained start, real hands until it bets big at true counts 3 and 4+ (`python -m app.blackjack_balance`, 20 seeds, RAM 8):

| GPU | Practice hands per real hand | Real hands to big bets at TC 3 and 4+ |
| --- | --- | --- |
| 0 | 0 | never (1 of 20 seeds within 30,000) |
| 4 | 40 | 16,500 (18 of 20) |
| 8 | 80 | 8,500 (17 of 20) |

Before, the bet table needed about 510,000 real hands (Step 3 above); an agent plays a few thousand in Stage 2. GPU no longer changes how play is learned (the diagnosis table is the same at GPU 0, 4 and 8: greedy -0.91%, live -1.02% after 10,000 hands).

**3. RAM 4-8: the bet spread.** RAM 3 still unlocks the count. Proposed job for RAM 4-8: they set the largest bet, 2x at RAM 3, then 4x, 6x, 8x, 10x and 12x at RAM 8 (`ram_spread`). Measured with the pacing bot, RAM 4-8 bought but without effect (`--bj ram_effect_cap=3`) and GPU without effect (`--bj practice_per_gpu=0`):

| 100 seeds, shipped (cautious) settings | Stage 2 median (p10-p90) | vs shipped | Resets | Blackjack profit |
| --- | --- | --- | --- | --- |
| Shipped | 127.3 (108.2-144.7) | | 25% | +$167 |
| RAM 4-8 without effect (spread stays 2x) | 128.9 (114.5-144.2) | 1.01x | 17% | -$37 |
| GPU without effect (no practice hands) | 132.5 (114.0-148.6) | 1.04x | 12% | -$449 |
| RAM and GPU both without effect (no count) | 159.3 (139.3-178.2) | 1.25x | 99% | -$6,522 |

With fast bets (16 seeds, before the cautious decision) the same checks gave 160.3 minutes for RAM 4-8 without effect and 99.6 for GPU off, against 71.7: there the spread and practice hands drove the pace. **With cautious bets RAM 4-8 and GPU are worth only 1-4% each**: the 5% cash cap usually limits the bet below the spread, and sitting out (from RAM 3) is what protects the bankroll. The count from RAM 3 is what makes RAM/GPU pass the 10% test.

**4. Edges, exact, and the rule sweep.** `python -m app.blackjack_balance` (2,000,000 hands): house edge **-0.915%** of the amount bet (+-0.08%; target -0.8% to -0.3%), counting edge with the reference 1/2/4/8x Hi-Lo spread **-0.009%** of the amount wagered (target +0.3% to +1.5%). Both MISS. `--sweep` measures every allowed setting (4, 5, 6, 7, 8 decks x 65/70/75/80% penetration x soft 17), 4,000,000 hands each:

| Setting | House edge | Counting edge |
| --- | --- | --- |
| 4 decks, 80%, stands soft 17 (shipped, best on both) | -0.894% | +0.021% |
| 4 decks, 75%, stands | -0.921% | -0.137% |
| 5 decks, 80%, stands | -0.950% | -0.084% |
| 6 decks, 80%, stands | -1.021% | -0.183% |
| 8 decks, 80%, stands | -0.960% | -0.352% |
| 4 decks, 80%, hits soft 17 | -1.094% | -0.122% |
| 8 decks, 65%, hits soft 17 (worst) | -1.191% | -0.807% |

**No allowed setting reaches either range**, so the rules are unchanged (already the best). The house edge is stuck near -0.9% because there are no splits, no surrender and doubles only on two cards; reaching -0.8% to -0.3% needs one of those back (double after a hit was measured below). The counting edge follows: the count only makes money at TC 2+ (+0.65%, +1.56%, +1.14% at TC 2, 3, 4+), which is 19% of hands.

#### Pacing with fast bets (the first attempt)

With the new mechanics at the old values (0.5 hands per spin, Bet size II step 25 cents) Stage 2 took 134-151 minutes on 16 seeds, because one slots seat earns half as much and blackjack can't make it up. Re-tuning the allowed values (1.0 hands per spin, step 100 cents, blackjack epsilon floor 0.002, cheapest-first order) brought the median to **71.7 minutes**, but **every run reset** (median 138 resets). That was mostly reset farming: full spreads on a small bankroll, then a free $100 that is bet on one hand. A spread of 1 unit at small cash and a 50-bet buffer (bot strategy) helped little; every variant that kept the pace kept the resets (step 50: 82.5 min, 100% reset; lower spread: 113 min, 100%).

#### Owner decision: cautious betting

Offered the choice between the fast setup (meets the pace, every run resets) and cautious betting (about half of runs reset, RAM and GPU matter, pace misses), the owner chose **cautious betting**. Two new blackjack settings, `sit_out` and `bet_cash_share`:

- **Sit out:** with the count, an agent doesn't bet where its estimate for the current count is 0 or below. It watches the hand (played with its best moves, no cash changes hands) and records the outcome in the bet table, so estimates keep improving. The card shows "sit out" in those rows and the number of hands sat out.
- **5% of cash:** a bet above 1x is never more than 5% of cash, rounded down to whole units.

Order search (16 seeds, cautious settings): farm last 125.5 (12% reset), retrain first + farm last 131.3 (38%), cheapest first 132.4 (50%), others 130-140 (56-100%). Shipped default order: **farm last**.

#### Before and after (100 seeds)

| | Before (2 seats, replay) | After (1 seat, practice, cautious) | Target |
| --- | --- | --- | --- |
| Stage 1 median (p10-p90) | 39.9 (33.9-48.4) | 39.9 (33.9-48.4) | unchanged |
| Stage 2 median (p10-p90) | 66.1 (63.2-70.5) | **127.3 (108.2-144.7)** | 72-88 (60-105): **MISS** |
| Runs that reset in Stage 2 | 7% | **25%** (max 8 resets) | at most half: **PASS** |
| RAM/GPU bought, no effect | 66.3 (1.00x) | **159.3 (1.25x)**, 99% reset | >= 1.1x slower: **PASS** |
| Slots only (necessity) | 64.5 (0.98x) | 129.7 (1.02x) | >= 1.5x: MISS |
| Blackjack profit in Stage 2, median | -$615 | **+$167** | |
| Agreement 40 min into Stage 2 | not in that report | 98.3% (median 4,439 hands) | >= 80% |

The values shipped (`app/blackjack.json`, `app/economy.json`): 1.0 hands per spin, Bet size II step 100 cents (unit $3-$9), blackjack epsilon 0.10 decaying x0.999 per hand to 0.002, spread 2/4/6/8/10/12x, 10 practice hands per GPU level, sit out on, 5% cash share, bet prior -5% worth 1,000 hands. The pretrained table was regenerated for the new play loop (1.2M hands, agreement 98.3%, greedy -0.83%, confirm -1.00%).

Why the pace misses: blackjack at these rules makes at most about +0.6-0.8% of a unit per hand even with ideal 12x bets at TC 2+, so with cautious bets it earns about break-even and Stage 2 runs at the speed of one slots seat (about two hours). Blackjack (with RAM and GPU) mostly matters as protection: without the count, agents lose and 99% of runs reset.

`tests/test_pacing.py`: the reset target and the RAM/GPU target are now normal tests (`test_stage2_resets_in_at_most_half_the_runs`, `test_ram_and_gpu_matter`); the pace target and the necessity check stay strict expected failures.

#### Options for the pace (not done; for the owner)

1. **A rule outside the allowed list.** Double after a hit (measured with a separately pretrained table): fast bets 69.2 minutes (100% reset); cautious 131 (69% reset), so on its own it doesn't fix the pace. Splits or late surrender would add more edge, but aren't built.
2. **Lower Stage 2 prices** (prices are fixed by the brief). Not measured; since blackjack earns about break-even, the time scales roughly with the price, so 72-88 minutes would need roughly 30-45% off.
3. **A Reset cost** (open since Phase 2): would let the fast setup ship without reset farming.
4. **Accept about two hours** for Stage 2 and move the target.

### Open after Phase 3

- [x] 1 slots seat, GPU practice hands, RAM bet spread (follow-up above).
- [ ] Stage 2 pace: pick one of the options above (rule outside the list, lower prices, Reset cost, or a new target).
- [ ] The edge targets: not reachable with the allowed rules (sweep above); needs a rule change or new targets.
