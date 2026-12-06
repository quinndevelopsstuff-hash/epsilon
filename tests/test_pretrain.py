"""The pretrained blackjack play table: what it is, how new agents use it, and that it can be rebuilt."""
from dataclasses import replace

import numpy as np
import pytest

from app.blackjack import N_STATES, BlackjackAgent, load_pretrained, load_rules
from app.blackjack_balance import _diag_job, evaluate_play
from app.config import load_game_config
from app.game import PlayerState, AgentSlot, advance, new_bj_agent, new_memory
from app.pretrain_blackjack import pretrain

RULES = load_rules()
CFG = load_game_config()


def test_shipped_table_matches_the_rules_and_the_stop_rule():
    table = load_pretrained(RULES)
    assert table is not None, "app/data/blackjack_pretrained.npz is missing: python -m app.pretrain_blackjack"
    assert table.q.shape == (N_STATES * 3,) and table.visits.shape == (N_STATES * 3,)
    meta = table.meta
    assert tuple(meta["rules_key"]) == RULES.key
    assert -0.010 <= meta["greedy_return"] <= -0.005 and -0.010 <= meta["confirm_return"] <= -0.005
    assert 0.90 <= meta["agreement"] <= 0.99      # about 98%: see DESIGN.md on why not 85%


def test_shipped_table_plays_close_to_basic_strategy():
    agent = BlackjackAgent.new(RULES, seed=0)
    assert agent.agreement() == pytest.approx(load_pretrained(RULES).meta["agreement"], abs=1e-4)
    # an evaluation set the pretrainer never saw
    assert -0.014 <= evaluate_play(agent, 400_000, 0.0, seed=99) <= -0.004


def test_new_blackjack_agents_start_from_the_table():
    table = load_pretrained(RULES)
    agent = new_bj_agent(CFG, np.random.default_rng(1))
    assert agent.q == pytest.approx(table.q.tolist()) and agent.visits == table.visits.tolist()
    assert agent.epsilon == RULES.epsilon_start == 0.10 and agent.min_epsilon == RULES.epsilon_min == 0.002
    assert agent.hands == 0 and agent.bet_counts == [0] * 7 and agent.bet_values == [0.0] * 7
    assert agent.q is not new_bj_agent(CFG).q                    # each agent gets its own copy
    agent.q[0] = 99.0
    assert load_pretrained(RULES).q[0] != 99.0
    # slots agents are unchanged
    slots = new_memory(CFG, "slots")
    assert slots.epsilon == CFG.epsilon_start and slots.min_epsilon == CFG.epsilon_min


def test_empty_setting_falls_back_to_the_old_start():
    agent = BlackjackAgent.new(replace(RULES, pretrained=""), seed=0)
    assert set(agent.q) == {RULES.q_init} and sum(agent.visits) == 0


def test_table_for_other_rules_is_refused():
    with pytest.raises(ValueError, match="other rules"):
        BlackjackAgent.new(replace(RULES, decks=6), seed=0)


def test_slider_sets_only_the_slots_floor():
    bj, slots = new_bj_agent(CFG), new_memory(CFG, "slots")
    p = PlayerState(bankroll_cents=10**8, levels={"exploration": 1, "blackjack": 1}, explore_floor=0.25,
                    agents=[AgentSlot(slots, game="slots", seat=0), AgentSlot(bj, game="blackjack", seat=1)])
    advance(p, CFG, np.random.default_rng(0))
    assert slots.min_epsilon == 0.25 and bj.min_epsilon == RULES.epsilon_min


def test_pretrained_agents_start_far_better_than_empty_ones():
    """The diagnosis (DESIGN.md): an empty table loses ~20% a hand after 1,000 hands; a pretrained one ~1%."""
    empty = _diag_job((RULES, 0, 0, 0, (1_000,), 100_000, 0.50, 0.9995, 0.05, False))
    warm = _diag_job((RULES, 0, 0, 0, (1_000,), 100_000, 0.50, 0.9995, 0.05, True))
    (_, _, ret_empty, live_empty, agr_empty, _), = empty.rows
    (_, eps, ret_warm, live_warm, agr_warm, _), = warm.rows
    assert ret_empty < -0.10 and live_empty < -0.15 and agr_empty < 0.70
    assert ret_warm > -0.02 and live_warm > -0.05 and agr_warm > 0.90
    assert eps < 0.10                      # blackjack epsilon decays from 0.10 per hand


def test_pretraining_is_reproducible():
    """Same seed, same table: rerunning the pretrainer gives the committed file (about 30 s)."""
    agent, meta = pretrain(RULES, log=lambda line: None)
    table = load_pretrained(RULES)
    assert meta["hands"] == table.meta["hands"]
    assert np.allclose(agent.q, table.q) and agent.visits == table.visits.tolist()
