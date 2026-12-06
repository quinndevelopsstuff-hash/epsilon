"""Blackjack balance: edges over 2,000,000 hands and learning speed (python -m app.blackjack_balance).

The brief's edge targets are not reachable by tuning only the allowed rules (decks 4-8, penetration
65-80%, soft 17); see docs/DESIGN.md, "Appendix: Phase 3". The targets are kept here as strict
expected failures: if they start passing, the xfail turns into an error and should be removed.
"""
from dataclasses import replace

import numpy as np
import pytest

from app.blackjack import Rules, load_rules
from app.blackjack_balance import (COUNT_TARGET, HOUSE_TARGET, learning_runs, measure_edges)

RULES = load_rules()
HANDS = 2_000_000


@pytest.fixture(scope="module")
def shipped_edges():
    return measure_edges(RULES, HANDS)


def test_shipped_rules_are_the_closest_allowed_setting(shipped_edges):
    """Documented result: 4 decks, 80% penetration, S17 loses about 0.92% flat and counting wins about 0.14%."""
    assert (RULES.decks, RULES.penetration, RULES.dealer_hits_soft17) == (4, 0.80, False)
    se = 1.15 / np.sqrt(HANDS)
    assert shipped_edges.house_edge == pytest.approx(-0.0092, abs=3 * se)
    assert shipped_edges.counting_edge == pytest.approx(0.0014, abs=0.0025)
    # counting works the way it should: the edge rises with the true count
    e = shipped_edges.bucket_edges
    assert e[0] < e[2] < e[5] and e[6] > 0.01


@pytest.mark.xfail(strict=True, reason="no allowed rule setting reaches the brief's edge targets (DESIGN.md)")
def test_edges_meet_the_brief_targets(shipped_edges):
    assert HOUSE_TARGET[0] <= shipped_edges.house_edge <= HOUSE_TARGET[1]
    assert COUNT_TARGET[0] <= shipped_edges.counting_edge <= COUNT_TARGET[1]


def test_proposed_rule_change_meets_both_targets():
    """Proposal in DESIGN.md: also allow doubling after a hit."""
    e = measure_edges(replace(RULES, double_after_hit=True), HANDS, seed=2)
    assert HOUSE_TARGET[0] <= e.house_edge <= HOUSE_TARGET[1], e.house_edge
    assert COUNT_TARGET[0] <= e.counting_edge <= COUNT_TARGET[1], e.counting_edge


def test_no_allowed_setting_reaches_the_house_edge_target():
    """The best allowed settings all lose more than 0.8% with basic strategy (smaller run, 1,000,000 hands)."""
    for decks, pen in ((4, 0.80), (4, 0.65), (6, 0.80), (8, 0.80)):
        e = measure_edges(Rules(decks=decks, penetration=pen), 1_000_000, seed=3)
        assert e.house_edge < HOUSE_TARGET[0], (decks, pen, e.house_edge)


def test_q_agent_learns_from_an_empty_table():
    """Reference only (game agents start from the pretrained table): from scratch, with the 0.0005 alpha
    floor and no count (RAM and GPU no longer change how play is learned), 120,000-160,000 hands to 90%
    agreement; half the seeds get there in 300,000."""
    runs = learning_runs(RULES, levels=((0, 0),), seeds=4, hands=300_000, every=10_000)
    reached = [r.hands_to_agreement() for r in runs]
    assert sum(h is not None for h in reached) >= 2, reached
    assert np.median([r.agreement[-1] for r in runs]) >= 0.88
    assert all(r.agreement[-1] > r.agreement[0] + 0.1 for r in runs)


def test_bet_table_learns_big_bets_at_high_counts():
    """With play fixed at basic strategy and GPU 4 practice hands, the bet table settles on big bets at
    true counts 3 and 4+ within 100,000 hands (most seeds within 20,000), at the game's exploration floor."""
    runs = learning_runs(RULES, levels=((4, 4),), seeds=4, hands=200_000, every=20_000, basic_play=True,
                         floor=RULES.epsilon_min)
    reached = [r.hands_to_big_bets() for r in runs]
    assert sum(h is not None for h in reached) >= 3, reached
    assert all(r.big_bets[-1] for r in runs if r.hands_to_big_bets() is not None)
