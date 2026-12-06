"""Blackjack rules, the basic-strategy reference and the Q-learning agent."""
from dataclasses import replace

import numpy as np
import pytest

from app.blackjack import (DOUBLE, HIT, N_STATES, STAND, BlackjackAgent, Rules, Shoe, agreement, basic_code,
                           basic_tables, bucket_index, counting_multiplier, load_rules, play_hand, state_index,
                           state_of)

RULES = load_rules()


class RiggedShoe(Shoe):
    """Deals the given cards in order (player, dealer up, player, dealer hole, then draws)."""

    def __init__(self, cards, rules=RULES):
        super().__init__(rules, np.random.default_rng(0))
        self.cards = list(cards) + [10] * 20
        self.pos = 0
        self.running = 0


def always(action):
    return lambda s, can_double: action if (action != DOUBLE or can_double) else HIT


def test_rules_file_is_within_the_allowed_ranges():
    assert 4 <= RULES.decks <= 8 and 0.65 <= RULES.penetration <= 0.80
    assert RULES.blackjack_pays == 1.5 and not RULES.double_after_hit  # fixed rules
    assert 0.5 <= RULES.hands_per_spin <= 1.0
    assert max(RULES.ram_spread) <= 12 and RULES.bet_unlock_ram == 3
    # RAM: the count at 3, then the bet spread grows to 12x at RAM 8; GPU: practice hands
    assert [RULES.max_multiplier(r) for r in range(9)] == [1, 1, 1, 2, 4, 6, 8, 10, 12]
    assert RULES.practice_hands(0) == 0 and RULES.practice_hands(8) == 8 * RULES.practice_per_gpu


def test_shoe_composition_and_reshuffle():
    shoe = Shoe(RULES, np.random.default_rng(1))
    assert len(shoe.cards) == 52 * RULES.decks
    assert sorted(set(shoe.cards)) == list(range(2, 12))
    assert shoe.cards.count(10) == 16 * RULES.decks and shoe.cards.count(11) == 4 * RULES.decks
    while not shoe.needs_shuffle():
        shoe.draw()
    assert shoe.pos == int(52 * RULES.decks * RULES.penetration)
    # the Hi-Lo count of a whole shoe is zero
    rest = sum((1 if c <= 6 else -1 if c >= 10 else 0) for c in shoe.cards[shoe.pos:])
    assert shoe.running + rest == 0
    shoe.shuffle()
    assert shoe.pos == 0 and shoe.running == 0


def test_hilo_true_count_truncates_toward_zero():
    shoe = Shoe(Rules(decks=4), np.random.default_rng(0))
    shoe.pos = 52 * 2                # two decks left
    shoe.running = 5
    assert shoe.true_count == 2      # 2.5 -> 2
    shoe.running = -5
    assert shoe.true_count == -2     # -2.5 -> -2, not -3
    shoe.running = 1
    assert shoe.true_count == 0
    assert [bucket_index(tc) for tc in (-9, -2, -1, 0, 1, 2, 3, 4, 7)] == [0, 0, 1, 2, 3, 4, 5, 6, 6]
    assert [counting_multiplier(tc) for tc in (-3, 0, 1, 2, 3, 4, 9)] == [1, 1, 1, 2, 4, 8, 8]


def test_hand_outcomes():
    # player blackjack (A,K) vs dealer 9,7: pays 3:2
    assert play_hand(RiggedShoe([11, 9, 10, 7]), always(STAND), RULES) == (1.5, [])
    # dealer blackjack (peek) beats a player 20 before any decision; vs a player blackjack it pushes
    assert play_hand(RiggedShoe([10, 11, 10, 10]), always(STAND), RULES) == (-1.0, [])
    assert play_hand(RiggedShoe([11, 11, 10, 10]), always(STAND), RULES) == (0.0, [])
    # 11 vs 6: double, draw a 10 (21); dealer 6+10 draws 10 and busts: +2
    profit, decisions = play_hand(RiggedShoe([5, 6, 6, 10, 10, 10]), always(DOUBLE), RULES)
    assert profit == 2.0 and decisions == [(state_index(11, 6, False), DOUBLE)]
    # hard 16 hits and busts: -1, one decision
    profit, decisions = play_hand(RiggedShoe([10, 9, 6, 9, 10]), always(HIT), RULES)
    assert profit == -1.0 and decisions == [(state_index(16, 9, False), HIT)]
    # a total of 21 stands by itself: 5+6 hit 10 -> 21, no second decision
    profit, decisions = play_hand(RiggedShoe([5, 9, 6, 9, 10]), always(HIT), RULES)
    assert decisions == [(state_index(11, 9, False), HIT)] and profit == 1.0   # dealer 18
    # push
    assert play_hand(RiggedShoe([10, 10, 9, 9]), always(STAND), RULES)[0] == 0.0


def test_dealer_soft_17_rule():
    cards = [10, 11, 8, 6, 10]   # player 18 stands; dealer A,6 = soft 17, then a 10 would make hard 17
    s17 = play_hand(RiggedShoe(cards), always(STAND), RULES)[0]
    h17_rules = replace(RULES, dealer_hits_soft17=True)
    h17 = play_hand(RiggedShoe(cards, h17_rules), always(STAND), h17_rules)[0]
    assert s17 == 1.0     # dealer stands on soft 17: 18 beats 17
    assert h17 == 1.0     # dealer hits: A,6,10 = hard 17, still loses to 18
    cards = [10, 11, 7, 6, 4]    # player 17 vs soft 17: push when standing; dealer hits to 21 under H17
    assert play_hand(RiggedShoe(cards), always(STAND), RULES)[0] == 0.0
    assert play_hand(RiggedShoe(cards, h17_rules), always(STAND), h17_rules)[0] == -1.0


def test_basic_strategy_chart():
    hard = {(16, 10): "H", (12, 4): "S", (12, 3): "H", (13, 2): "S", (11, 10): "Dh", (11, 11): "H",
            (10, 9): "Dh", (10, 10): "H", (9, 3): "Dh", (9, 2): "H", (8, 6): "H", (17, 11): "S"}
    for (total, up), code in hard.items():
        assert basic_code(total, up, False) == code, (total, up)
    soft = {(18, 2): "S", (18, 3): "Ds", (18, 9): "H", (17, 3): "Dh", (13, 5): "Dh", (13, 4): "H", (19, 6): "S",
            (12, 6): "H"}
    for (total, up), code in soft.items():
        assert basic_code(total, up, True) == code, (total, up)
    # dealer hits soft 17: the three known differences
    assert basic_code(11, 11, False, h17=True) == "Dh"
    assert basic_code(18, 2, True, h17=True) == "Ds" and basic_code(19, 6, True, h17=True) == "Ds"
    first, later = basic_tables(False)
    s = state_index(11, 6, False)
    assert first[s] == DOUBLE and later[s] == HIT
    assert all(state_index(*state_of(i)) == i for i in range(N_STATES))


def test_q_update_formula():
    agent = BlackjackAgent(rules=replace(RULES, q_init=0.0), seed=0)
    s, s2 = state_index(12, 10, False), state_index(17, 10, False)
    agent.q[s2 * 3 + HIT], agent.q[s2 * 3 + STAND] = -0.6, -0.4
    a0 = RULES.alpha_start
    agent.learn(s, HIT, 0.0, s2)              # Q += alpha * (0 + max(-0.6, -0.4) - 0); double is not a next action
    assert agent.q[s * 3 + HIT] == pytest.approx(a0 * -0.4)
    agent.learn(s, STAND, -1.0, -1)           # terminal: next-state value 0
    assert agent.q[s * 3 + STAND] == pytest.approx(-a0)
    agent.learn(s, HIT, 0.0, s2)              # second visit: alpha decays
    a1 = RULES.alpha_start / (1 + RULES.alpha_decay)
    assert agent.q[s * 3 + HIT] == pytest.approx(a0 * -0.4 + a1 * (-0.4 - a0 * -0.4))
    assert agent.visits[s * 3 + HIT] == 2


def test_alpha_reaches_its_floor():
    agent = BlackjackAgent(rules=RULES, seed=0)
    agent.visits[0] = 10**6
    assert agent.alpha(0) == RULES.alpha_min
    assert agent.alpha(1) == RULES.alpha_start


@pytest.mark.parametrize("ram,gpu", [(0, 8), (2, 8), (3, 0), (3, 4), (8, 8)])
def test_practice_hands_train_only_the_bet_table(ram, gpu):
    """GPU: practice_per_gpu x GPU free hands after every real hand, once the count is unlocked (RAM 3).
    No cash, no real shoe, no play-table updates."""
    agent = BlackjackAgent.new(RULES, seed=3)
    calls = {"learn": 0}
    real_learn = agent.learn

    def counting_learn(*args):
        calls["learn"] += 1
        real_learn(*args)
    agent.learn = counting_learn
    hands = 300
    res = agent.play(10**9, hands, 100, 100, ram, gpu)
    counting = ram >= 3
    assert agent.practice == (hands * RULES.practice_hands(gpu) if counting else 0)
    assert res.hands + res.watched == hands                       # every real hand was dealt from the real shoe
    assert calls["learn"] <= 6 * res.hands                         # play table: real decisions only
    if counting:
        assert sum(agent.bet_counts) == hands + agent.practice     # each real, watched or practice hand is a sample
        assert agent.practice_shoe is not agent.shoe
    else:
        assert sum(agent.bet_counts) == 0 and agent.practice_shoe is None


def test_practice_hands_cost_nothing_and_leave_the_real_shoe_alone():
    a, b = BlackjackAgent.new(RULES, seed=9), BlackjackAgent.new(RULES, seed=9)
    a.play(10**9, 1, 100, 100, 3, 0)
    b.play(10**9, 1, 100, 100, 3, 8)
    assert a.shoe.pos == b.shoe.pos and b.practice == RULES.practice_hands(8)
    b.practise(500)
    assert b.shoe.pos == a.shoe.pos                                # real shoe untouched by practice


def test_bet_table_locked_below_ram_3():
    agent = BlackjackAgent(rules=RULES, seed=1)
    agent.bet_values = [1.0] * 7            # would bet the maximum if it could
    agent.bet_counts = [10**6] * 7
    res = agent.play(10**9, 500, 300, 100, ram=2)
    assert agent.bet_counts == [10**6] * 7 and agent.last_bucket is None
    assert res.wagered_cents <= 500 * 2 * 300        # never more than one unit (doubled at most)
    res = agent.play(10**9, 500, 300, 100, ram=3)
    assert sum(agent.bet_counts) == 7 * 10**6 + 500
    assert res.wagered_cents > 500 * 1.5 * 300       # now it bets 2 units (RAM 3's spread)
    res = agent.play(10**9, 500, 300, 100, ram=8)
    assert res.wagered_cents > 500 * 10 * 300        # and 12 units at RAM 8


def test_bet_table_estimate_and_choice():
    agent = BlackjackAgent(rules=RULES, seed=1)
    assert agent.greedy_multiplier(5) == 1               # cautious prior: starts at 1x
    agent.bet_counts[5], agent.bet_values[5] = 10_000, 0.012
    assert agent.bet_estimate(5) > 0 and agent.greedy_multiplier(5) == max(RULES.ram_spread)
    assert agent.greedy_multiplier(5, cap=4) == 4         # RAM sets the largest bet
    agent.bet_counts[1], agent.bet_values[1] = 10_000, -0.02
    assert agent.greedy_multiplier(1) == 1
    agent.bet_counts[6], agent.bet_values[6] = 5, 0.4    # a few lucky hands aren't enough
    assert agent.greedy_multiplier(6) == 1


def test_bet_is_clipped_to_cash():
    agent = BlackjackAgent(rules=replace(RULES, bet_cash_share=0.0), seed=2)
    agent.bet_values, agent.bet_counts = [1.0] * 7, [10**6] * 7
    res = agent.play(700, 1, 300, 100, ram=8)            # 12 x $3 = $36, but only $7 in cash
    assert res.hands == 1 and res.wagered_cents == 700   # can't double with $7 behind a $7 bet
    assert agent.play(99, 5, 300, 100, ram=0).hands == 0  # below the table minimum


def test_state_round_trip_keeps_learning():
    agent = BlackjackAgent(rules=RULES, seed=4)
    res = agent.play(10**9, 2000, 100, 100, 2, 1)       # no count yet: plays every hand
    agent.play(10**9, 200, 100, 100, 3, 1)               # with the count: practice hands (it may sit out)
    clone = BlackjackAgent.from_state(agent.to_state(), rules=RULES)
    assert clone.q == pytest.approx(agent.q, abs=1e-5) and clone.visits == agent.visits
    assert clone.hands == agent.hands >= res.hands == 2000 and clone.epsilon == agent.epsilon
    assert clone.bet_counts == agent.bet_counts
    assert clone.practice == agent.practice > 0
    assert clone.shoe is None and clone.practice_shoe is None     # shoes are in memory only


def test_agreement_is_one_for_basic_strategy_and_lower_for_a_bad_table():
    first, later = basic_tables(RULES.dealer_hits_soft17)
    q = np.zeros((N_STATES, 3))
    for s in range(N_STATES):
        q[s, later[s]] = 1.0
        if first[s] == DOUBLE:
            q[s, DOUBLE] = 2.0
    assert agreement(q.ravel(), RULES) == pytest.approx(1.0)
    always_hit = np.zeros((N_STATES, 3))
    always_hit[:, HIT] = 1.0
    assert agreement(always_hit.ravel(), RULES) < 0.6


def test_agent_learns_and_never_reads_the_chart(monkeypatch):
    import app.blackjack as bj
    agent = BlackjackAgent(rules=RULES, seed=5, min_epsilon=0.05)
    monkeypatch.setattr(bj, "basic_policy", lambda *a: pytest.fail("the agent must not use the chart"))
    before = agent.agreement()
    agent.play(10**9, 20_000, 100, 100, 0, 0)
    assert agent.agreement() > before + 0.15


def test_big_bets_never_exceed_a_share_of_cash():
    """A bet above 1x is at most bet_cash_share of cash (5%); 1x is always allowed."""
    agent = BlackjackAgent(rules=RULES, seed=4)
    agent.bet_values, agent.bet_counts = [1.0] * 7, [10**6] * 7
    res = agent.play(20_000, 200, 300, 100, ram=8)            # $200: 5% = $10 -> at most 3 units of $3
    assert max(r for r in [res.wagered_cents]) <= 200 * 2 * 3 * 300
    rich = agent.play(10**9, 200, 300, 100, ram=8)
    assert rich.wagered_cents >= 200 * 12 * 300


def test_sits_out_where_the_count_says_the_player_loses():
    agent = BlackjackAgent(rules=RULES, seed=5)
    agent.bet_counts = [10**6] * 7
    agent.bet_values = [-0.02, -0.01, -0.005, -0.001, 0.005, 0.01, 0.01]
    pos = agent.shoe
    res = agent.play(10**9, 2000, 300, 100, ram=3)
    assert res.watched > 0 and res.hands > 0 and res.hands + res.watched == 2000
    # without the count (RAM < 3) it plays every hand
    res = agent.play(10**9, 500, 300, 100, ram=2)
    assert res.watched == 0 and res.hands == 500
