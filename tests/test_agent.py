import numpy as np

from app.agents import EpsilonGreedyAgent, agent_from_state
from app.config import load_game_config
from app.balance import evaluate
from app.game import new_agent, play

CFG = load_game_config()
MACHINE_5 = 4  # zero-based index


def run(seed, spins):
    rng = np.random.default_rng(seed)
    agent = new_agent(CFG, rng)
    result = play(agent, CFG, bankroll_cents=10**9, n_spins=spins, rng=rng)
    return agent, result


def test_epsilon_schedule():
    agent = new_agent(CFG, np.random.default_rng(0))
    assert (CFG.epsilon_start, CFG.epsilon_decay, CFG.epsilon_min) == (0.50, 0.9995, 0.05)
    assert agent.epsilon == 0.50
    agent.update(0, 1.0)
    assert np.isclose(agent.epsilon, 0.50 * 0.9995)
    for _ in range(20000):
        agent.update(0, 1.0)
    assert agent.epsilon == 0.05


def test_running_average():
    agent = EpsilonGreedyAgent(3, seed=0)
    for r in (2.0, 0.0, 4.0):
        agent.update(1, r)
    assert agent.counts.tolist() == [0, 3, 0]
    assert np.isclose(agent.values[1], 2.0)


def test_same_seed_same_play():
    a, ra = run(123, 500)
    b, rb = run(123, 500)
    assert ra.machines == rb.machines and ra.payouts == rb.payouts
    assert a.to_state() == b.to_state()


def test_state_round_trip():
    agent, _ = run(7, 300)
    clone = agent_from_state(agent.kind, agent.to_state())
    assert clone.to_state() == agent.to_state()


def test_favors_machine_5_with_fixed_seed():
    """Acceptance check: after a few thousand spins the agent mostly plays machine 5."""
    agent, result = run(seed=1, spins=5000)
    assert agent.greedy_action() == MACHINE_5
    last = np.array(result.machines[-1000:])
    assert (last == MACHINE_5).mean() > 0.8


def test_balance_over_100_seeds():
    """Balance targets, under real game rules (start at $100, stop when broke), seeds 0-99, 5,000 spins:
    the agent ends up preferring machine 5 in at least 85% of seeds, and finishes above
    the starting bankroll in at least 70%. Run `python -m app.balance` to see the full report.
    """
    report = evaluate(CFG, seeds=100, spins=5000)
    assert report.prefers_5 >= 0.85, report
    assert report.above_start >= 0.70, report
    assert report.not_broke >= report.above_start
    assert int(np.argmax(report.final_choice)) == MACHINE_5
