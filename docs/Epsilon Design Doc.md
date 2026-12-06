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
