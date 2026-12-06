import numpy as np

from app.agents import EpsilonGreedyAgent, agent_from_state
from app.config import load_game_config
from app.game import new_agent, play

CFG = load_game_config()
MACHINE_5 = 4  # zero-based index


def run(seed, spins):
    rng = np.random.default_rng(seed)
    agent = new_agent(CFG, rng)
    result = play(agent, CFG, bankroll_cents=10**9, n_spins=spins, rng=rng)
    return agent, result


def test_epsilon_schedule():
    agent = EpsilonGreedyAgent(5, seed=0)
    assert agent.epsilon == 0.30
    agent.update(0, 1.0)
    assert np.isclose(agent.epsilon, 0.30 * 0.9995)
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


def test_machine_5_is_the_most_common_final_choice():
    """Machine 5 pays best but is noisy, so it doesn't win every run; it should win more runs than any other."""
    picks = np.zeros(len(CFG.machines), dtype=int)
    for seed in range(100):
        agent, _ = run(seed, 5000)
        picks[agent.greedy_action()] += 1
    assert picks.argmax() == MACHINE_5, picks
