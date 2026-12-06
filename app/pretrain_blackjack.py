"""Train the blackjack play table offline and save it as the starting point for new agents.

    python -m app.pretrain_blackjack                 # writes app/data/blackjack_pretrained.npz
    python -m app.pretrain_blackjack --check         # only report what is saved

Training is the agent's own Q-learning (same update, same hands), with settings meant for offline use:
a fixed seed, a fixed behaviour epsilon (random actions keep every state-action visited) and a learning
rate that keeps falling (alpha = 0.1 / (1 + 0.1 x visits), no 0.002 floor), so the table settles instead
of drifting. There is no replay and no bet table. Every `--every` hands the greedy table is measured:

- greedy return: profit per hand, flat bet, over `--eval-hands` hands on fixed evaluation shoes;
- agreement with basic strategy, weighted by how often each decision occurs.

Training stops at the first checkpoint whose greedy return is inside [--min-return, --max-return] and
is confirmed on a second, independent set of `--confirm-hands` hands. The chart is used only for the
report; the stop rule is the return (the agreement target of about 85% can't be had together with a
return of -1.0% or better: see docs/DESIGN.md, Phase 3 follow-up).
"""
from __future__ import annotations

import argparse
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from .blackjack import HERE, BlackjackAgent, Rules, load_pretrained, load_rules, save_pretrained
from .blackjack_balance import evaluate_play

SEED = 20261206
EVAL_SEED = 777
CONFIRM_SEED = 4242


def pretrain(rules: Rules, seed: int = SEED, behaviour_epsilon: float = 0.3, every: int = 100_000,
             max_hands: int = 20_000_000, min_return: float = -0.010, max_return: float = -0.005,
             eval_hands: int = 1_000_000, confirm_hands: int = 2_000_000, log=print) -> tuple[BlackjackAgent, dict]:
    train_rules = replace(rules, alpha_min=1e-6, q_init=0.0)
    agent = BlackjackAgent(epsilon=behaviour_epsilon, decay=1.0, min_epsilon=behaviour_epsilon, rules=train_rules,
                           rng=np.random.default_rng(seed))
    done = 0
    t0 = time.time()
    while done < max_hands:
        agent.play(10**12, every, 100, 100, 0, 0)
        done += every
        ret = evaluate_play(agent, eval_hands, 0.0, seed=EVAL_SEED)
        agr = agent.agreement()
        line = f"{done:>11,} hands  agreement {agr * 100:5.1f}%  greedy return {ret * 100:+.2f}%"
        if min_return <= ret <= max_return:
            confirm = evaluate_play(agent, confirm_hands, 0.0, seed=CONFIRM_SEED)
            line += f"  confirm {confirm * 100:+.2f}%"
            if min_return <= confirm <= max_return:
                log(line + "  -> stop")
                meta = {"seed": seed, "hands": done, "behaviour_epsilon": behaviour_epsilon,
                        "agreement": round(agr, 4), "greedy_return": round(ret, 5),
                        "confirm_return": round(confirm, 5), "eval_hands": eval_hands,
                        "confirm_hands": confirm_hands, "seconds": round(time.time() - t0, 1)}
                return agent, meta
        log(line)
    raise RuntimeError(f"no checkpoint inside the return range within {max_hands:,} hands")


def main() -> None:
    ap = argparse.ArgumentParser(prog="python -m app.pretrain_blackjack")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--epsilon", type=float, default=0.3, help="behaviour epsilon while training")
    ap.add_argument("--every", type=int, default=100_000)
    ap.add_argument("--min-return", type=float, default=-1.0, help="percent")
    ap.add_argument("--max-return", type=float, default=-0.5, help="percent")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    rules = load_rules()
    out = args.out or HERE / rules.pretrained
    if args.check:
        table = load_pretrained(rules)
        print("no pretrained table" if table is None else f"{out}: {table.meta}")
        return
    agent, meta = pretrain(rules, args.seed, args.epsilon, args.every,
                           min_return=args.min_return / 100, max_return=args.max_return / 100)
    save_pretrained(out, agent.q, agent.visits, rules, meta)
    print(f"saved {out} ({out.stat().st_size:,} bytes): {meta}")


if __name__ == "__main__":
    main()
