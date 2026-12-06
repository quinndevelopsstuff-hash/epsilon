"""Blackjack: the shoe, one hand of play, the basic-strategy reference and the Q-learning agent.

Rules (app/blackjack.json): a shoe of N decks reshuffled once `penetration` of it has been dealt,
dealer peeks for blackjack, dealer stands (or hits) soft 17, blackjack pays 3:2, double on any
first two cards, no splits, no surrender, no insurance.

The agent learns two tables:

- the play table, a Q-table over (player total 4-21, dealer upcard 2-11, soft flag) x (hit, stand,
  double), updated with Q(s,a) += alpha * (r + max Q(s',.) - Q(s,a)), no discounting, the next-state
  value 0 when the hand ends, and replayed from a buffer after every hand;
- the bet table (from RAM level 3), one estimate per Hi-Lo true-count bucket of the profit per unit
  of bet in that bucket. A multiplier m is worth m times the estimate, so the greedy choice is the
  largest multiplier when the estimate is positive and the smallest otherwise.

New agents start from a pretrained play table (app/data/blackjack_pretrained.npz, made offline by
`python -m app.pretrain_blackjack`); the bet table always starts empty.

The basic-strategy chart is only used to measure the agent, never to choose its actions (the
pretrainer uses it only to decide when to stop).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable

import numpy as np

from .agents import Agent, register

HERE = Path(__file__).resolve().parent

HIT, STAND, DOUBLE = 0, 1, 2
ACTIONS = ("hit", "stand", "double")
TOTALS = range(4, 22)
UPCARDS = range(2, 12)      # 11 = ace
N_STATES = len(TOTALS) * len(UPCARDS) * 2
BUCKETS = (-2, -1, 0, 1, 2, 3, 4)   # true count <= -2, ..., >= 4
BUCKET_LABELS = ("≤-2", "-1", "0", "1", "2", "3", "≥4")

# Hi-Lo tags by card value (index 2..11): 2-6 = +1, 7-9 = 0, tens and aces = -1.
HILO = (0, 0, 1, 1, 1, 1, 1, 0, 0, 0, -1, -1)
ONE_DECK = [v for v in range(2, 10) for _ in range(4)] + [10] * 16 + [11] * 4


@dataclass(frozen=True)
class Rules:
    decks: int = 6
    penetration: float = 0.75
    dealer_hits_soft17: bool = False
    blackjack_pays: float = 1.5
    double_after_hit: bool = False       # not part of the brief's rules; only for measuring a proposal
    # Learning and pacing settings.
    hands_per_spin: float = 0.5          # blackjack hands per tick relative to slots spins (0.5-1)
    alpha_start: float = 0.10
    alpha_decay: float = 0.1             # alpha = alpha_start / (1 + alpha_decay * visits of that state-action)
    alpha_min: float = 0.002
    q_init: float = 1.0                  # optimistic start: untried actions get tried until their samples say otherwise
    replay_weight: float = 1.0           # learning weight of one hand's replay, spread over its samples
    replay_batch: int = 4                # transitions sampled per replay update
    bet_multipliers: tuple[int, ...] = (1, 2, 4, 8)
    bet_alpha_min: float = 0.0           # 0 = plain running average per bucket, like the slots bandit
    bet_prior: float = -0.05             # each bucket's estimate starts here, worth bet_prior_hands hands,
    bet_prior_hands: int = 100           # so a few lucky hands can't switch a bucket to the biggest bet
    bet_unlock_ram: int = 3
    replay_base: int = 500
    replay_per_ram: int = 1000
    # Exploration for blackjack agents (separate from slots and the Stage 1 slider).
    epsilon_start: float = 0.10
    epsilon_decay: float = 0.9995        # per hand
    epsilon_min: float = 0.02
    pretrained: str = "data/blackjack_pretrained.npz"   # relative to app/; "" = start from q_init
    ram_gpu_effects: bool = True         # False only for measuring: RAM and GPU are bought but do nothing

    @property
    def key(self) -> tuple:
        return (self.decks, self.penetration, self.dealer_hits_soft17, self.blackjack_pays, self.double_after_hit)

    def replay_capacity(self, ram: int) -> int:
        return self.replay_base + self.replay_per_ram * ram


def load_rules(path: Path = HERE / "blackjack.json") -> Rules:
    data = {k: v for k, v in json.loads(path.read_text()).items() if not k.startswith("_")}
    if "bet_multipliers" in data:
        data["bet_multipliers"] = tuple(int(m) for m in data["bet_multipliers"])
    rules = Rules(**data)
    if not (4 <= rules.decks <= 8 and 0.65 <= rules.penetration <= 0.80):
        raise ValueError("blackjack.json: decks must be 4-8 and penetration 0.65-0.80")
    return rules


class PretrainedTable:
    """The offline-trained play table new agents start from."""

    def __init__(self, q: np.ndarray, visits: np.ndarray, meta: dict[str, Any]):
        self.q, self.visits, self.meta = q, visits, meta


def save_pretrained(path: Path, q, visits, rules: Rules, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = dict(meta, rules_key=list(rules.key))
    with open(path, "wb") as f:   # np.savez would append .npz to a path object without it
        np.savez_compressed(f, q=np.asarray(q, dtype=np.float64), visits=np.asarray(visits, dtype=np.int64),
                            meta=np.array(json.dumps(meta)))


@lru_cache(maxsize=4)
def _load_pretrained(path: str, rules_key: tuple) -> PretrainedTable | None:
    p = Path(path)
    if not p.exists():
        return None
    with np.load(p) as data:
        meta = json.loads(str(data["meta"]))
        if tuple(meta.get("rules_key", ())) != rules_key:
            raise ValueError(f"{p} was trained for other rules {meta.get('rules_key')}; "
                             f"run python -m app.pretrain_blackjack")
        q, visits = data["q"], data["visits"]
        if q.shape != (N_STATES * 3,) or visits.shape != (N_STATES * 3,):
            raise ValueError(f"{p} has the wrong shape; run python -m app.pretrain_blackjack")
        return PretrainedTable(q.copy(), visits.copy(), meta)


def load_pretrained(rules: Rules) -> PretrainedTable | None:
    """The pretrained table for these rules, or None when rules.pretrained is empty or the file is missing."""
    if not rules.pretrained:
        return None
    return _load_pretrained(str(HERE / rules.pretrained), tuple(rules.key))


def state_index(total: int, upcard: int, soft: bool) -> int:
    return ((total - 4) * 10 + (upcard - 2)) * 2 + int(soft)


def state_of(index: int) -> tuple[int, int, bool]:
    soft = bool(index % 2)
    rest = index // 2
    return rest // 10 + 4, rest % 10 + 2, soft


def bucket_index(true_count: int) -> int:
    return min(max(true_count, -2), 4) + 2


# ---- the shoe --------------------------------------------------------------------------------

class Shoe:
    """A multi-deck shoe with a Hi-Lo running count. Every card is counted as it is dealt."""

    def __init__(self, rules: Rules, rng: np.random.Generator):
        self.rng = rng
        self.n_cards = 52 * rules.decks
        self.cut = int(self.n_cards * rules.penetration)
        self._base = np.array(ONE_DECK * rules.decks, dtype=np.int8)
        self.cards: list[int] = []
        self.pos = 0
        self.running = 0
        self.shuffles = 0
        self.shuffle()

    def shuffle(self) -> None:
        self.cards = self.rng.permutation(self._base).tolist()
        self.pos = 0
        self.running = 0
        self.shuffles += 1

    def draw(self) -> int:
        c = self.cards[self.pos]
        self.pos += 1
        self.running += HILO[c]
        return c

    def needs_shuffle(self) -> bool:
        return self.pos >= self.cut

    @property
    def decks_remaining(self) -> float:
        return (self.n_cards - self.pos) / 52

    @property
    def true_count(self) -> int:
        """Running count / decks remaining, truncated toward zero."""
        return int(self.running / self.decks_remaining)


# ---- one hand --------------------------------------------------------------------------------

def play_hand(shoe: Shoe, choose: Callable[[int, bool], int], rules: Rules,
              can_double: bool = True) -> tuple[float, list[tuple[int, int]]]:
    """Deal and play one hand. choose(state, double_allowed) -> action.

    Returns the profit in units of the initial bet (a won double is +2, a blackjack +1.5) and the
    decisions taken as (state, action). Totals of 21 stand automatically, so they are never decisions.
    """
    draw = shoe.draw
    p1, up, p2, hole = draw(), draw(), draw(), draw()
    total, aces = p1 + p2, (p1 == 11) + (p2 == 11)
    if total == 22:
        total, aces = 12, aces - 1
    dtotal, daces = up + hole, (up == 11) + (hole == 11)
    if dtotal == 22:
        dtotal, daces = 12, daces - 1
    if dtotal == 21:  # dealer peeks: a dealer blackjack ends the hand at once
        return (0.0 if total == 21 else -1.0), []
    if total == 21:
        return rules.blackjack_pays, []

    decisions: list[tuple[int, int]] = []
    mult = 1
    first = can_double
    up_part = (up - 2) * 2
    while total < 21:
        s = (total - 4) * 20 + up_part + (aces > 0)
        a = choose(s, first)
        decisions.append((s, a))
        if a == STAND:
            break
        c = draw()
        total += c
        if c == 11:
            aces += 1
        if total > 21 and aces:
            total -= 10
            aces -= 1
        if a == DOUBLE:
            mult = 2
            break
        first = first and rules.double_after_hit
    if total > 21:
        return -float(mult), decisions

    h17 = rules.dealer_hits_soft17
    while dtotal < 17 or (h17 and dtotal == 17 and daces):
        c = draw()
        dtotal += c
        if c == 11:
            daces += 1
        if dtotal > 21 and daces:
            dtotal -= 10
            daces -= 1
    if dtotal > 21 or total > dtotal:
        return float(mult), decisions
    if total == dtotal:
        return 0.0, decisions
    return -float(mult), decisions


# ---- basic strategy (reference only) ---------------------------------------------------------

def basic_code(total: int, up: int, soft: bool, h17: bool = False) -> str:
    """Basic strategy for multi-deck, no splits, no surrender, double any two, dealer peeks.

    H = hit, S = stand, Dh = double (else hit), Ds = double (else stand).
    """
    if soft:
        if total >= 20:
            return "S"
        if total == 19:
            return "Ds" if (h17 and up == 6) else "S"
        if total == 18:
            if 3 <= up <= 6 or (h17 and up == 2):
                return "Ds"
            return "S" if up in (2, 7, 8) else "H"
        if total == 17:
            return "Dh" if 3 <= up <= 6 else "H"
        if total in (15, 16):
            return "Dh" if 4 <= up <= 6 else "H"
        if total in (13, 14):
            return "Dh" if 5 <= up <= 6 else "H"
        return "H"  # soft 12: a pair of aces, which can't be split here
    if total >= 17:
        return "S"
    if total >= 13:
        return "S" if up <= 6 else "H"
    if total == 12:
        return "S" if 4 <= up <= 6 else "H"
    if total == 11:
        return "Dh" if (up <= 10 or h17) else "H"
    if total == 10:
        return "Dh" if up <= 9 else "H"
    if total == 9:
        return "Dh" if 3 <= up <= 6 else "H"
    return "H"


def _code_action(code: str, can_double: bool) -> int:
    if code == "H":
        return HIT
    if code == "S":
        return STAND
    if can_double:
        return DOUBLE
    return HIT if code == "Dh" else STAND


@lru_cache(maxsize=4)
def basic_tables(h17: bool) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Basic-strategy action per state index: (with double allowed, without)."""
    first, later = [], []
    for s in range(N_STATES):
        code = basic_code(*state_of(s), h17=h17)
        first.append(_code_action(code, True))
        later.append(_code_action(code, False))
    return tuple(first), tuple(later)


def basic_policy(rules: Rules) -> Callable[[int, bool], int]:
    first, later = basic_tables(rules.dealer_hits_soft17)
    return lambda s, can_double: first[s] if can_double else later[s]


def counting_multiplier(true_count: int, multipliers: tuple[int, ...] = (1, 2, 4, 8)) -> int:
    """The balance tool's reference spread: 1x at a true count of 1 or less, 2x at 2, 4x at 3, 8x at 4+."""
    if true_count <= 1:
        return multipliers[0]
    return multipliers[min(true_count - 1, len(multipliers) - 1)]


@lru_cache(maxsize=8)
def state_weights(rules_key: tuple, hands: int = 300_000, seed: int = 12345) -> tuple[np.ndarray, np.ndarray]:
    """How often each decision occurs under basic strategy: (first decisions, later decisions)."""
    decks, penetration, h17, pays, dah = rules_key
    rules = Rules(decks=decks, penetration=penetration, dealer_hits_soft17=h17, blackjack_pays=pays,
                  double_after_hit=dah)
    shoe = Shoe(rules, np.random.default_rng(seed))
    policy = basic_policy(rules)
    first = np.zeros(N_STATES)
    later = np.zeros(N_STATES)
    for _ in range(hands):
        if shoe.needs_shuffle():
            shoe.shuffle()
        _, decisions = play_hand(shoe, policy, rules)
        for i, (s, _a) in enumerate(decisions):
            (first if i == 0 else later)[s] += 1
    total = first.sum() + later.sum()
    return first / total, later / total


def agreement(q: list[float] | np.ndarray, rules: Rules) -> float:
    """Share of decisions, weighted by how often each occurs, where the greedy action matches basic strategy."""
    first_w, later_w = state_weights(rules.key)
    best_first, best_later = basic_tables(rules.dealer_hits_soft17)
    qa = np.asarray(q, dtype=float).reshape(N_STATES, 3)
    hs = np.where(qa[:, STAND] > qa[:, HIT], STAND, HIT)
    with_double = np.where(qa[:, DOUBLE] > qa[:, :2].max(axis=1), DOUBLE, hs)
    agree = (first_w * (with_double == np.array(best_first))).sum() + (later_w * (hs == np.array(best_later))).sum()
    return float(agree)


# ---- the Q-learning agent --------------------------------------------------------------------

@lru_cache(maxsize=16)
def _alpha_table(start: float, decay: float, floor: float) -> tuple[float, ...]:
    """alpha after n updates = start / (1 + decay * n), until it reaches the floor."""
    out = []
    while len(out) < 2_000_000:
        a = start / (1 + decay * len(out))
        if a <= floor:
            break
        out.append(a)
    return tuple(out)


@dataclass
class HandsResult:
    hands: int = 0
    wagered_cents: int = 0
    profit_cents: int = 0
    returns: list[float] = field(default_factory=list)   # per hand: payout per $1 wagered


@register
class BlackjackAgent(Agent):
    """Q-learning for hit/stand/double, a bandit over true-count buckets for the bet, and a replay buffer.

    The replay buffer and the shoe live in memory only; to_state() keeps the learned tables.
    """

    kind = "q_blackjack"

    def __init__(self, epsilon: float = 0.50, decay: float = 0.9995, min_epsilon: float = 0.05,
                 rules: Rules | None = None, rng: np.random.Generator | None = None, seed: int | None = None):
        super().__init__(rng=rng, seed=seed)
        self.rules = rules or Rules()
        self.epsilon = float(epsilon)
        self.decay = float(decay)
        self.min_epsilon = float(min_epsilon)
        self.q = [self.rules.q_init] * (N_STATES * 3)
        self.visits = [0] * (N_STATES * 3)   # real (not replayed) updates per state and action
        self.hands = 0
        self.bet_values = [0.0] * len(BUCKETS)
        self.bet_counts = [0] * len(BUCKETS)
        self.replay: list[tuple[int, int, float, int]] = []
        self.replay_pos = 0
        self.shoe: Shoe | None = None
        self.last_bucket: int | None = None
        self._u: list[float] = []
        self._ui = 0

    # cheap uniforms from the seeded NumPy generator, drawn in blocks
    def _rand(self) -> float:
        if self._ui >= len(self._u):
            self._u = self.rng.random(4096).tolist()
            self._ui = 0
        self._ui += 1
        return self._u[self._ui - 1]

    def alpha(self, i: int) -> float:
        """Learning rate for one state-action: alpha_start * alpha_decay^visits, down to alpha_min."""
        table = _alpha_table(self.rules.alpha_start, self.rules.alpha_decay, self.rules.alpha_min)
        n = self.visits[i]
        return table[n] if n < len(table) else self.rules.alpha_min

    def greedy(self, s: int, can_double: bool) -> int:
        q = self.q
        b = s * 3
        a = STAND if q[b + 1] > q[b] else HIT
        if can_double and q[b + 2] > q[b + a]:
            return DOUBLE
        return a

    def choose_action(self, s: int, can_double: bool) -> int:
        if self._rand() < self.epsilon:
            return int(self._rand() * (3 if can_double else 2))
        return self.greedy(s, can_double)

    def learn(self, s: int, a: int, r: float, s2: int, real: bool = True, scale: float = 1.0) -> None:
        """One Q-learning update: Q(s,a) += alpha * (r + max over hit/stand of Q(s') - Q(s,a)).

        s2 = -1 when the hand ended (next-state value 0). A later decision can't double, so the max
        is over hit and stand only.
        """
        q = self.q
        target = r
        if s2 >= 0:
            b2 = s2 * 3
            target += q[b2] if q[b2] >= q[b2 + 1] else q[b2 + 1]
        i = s * 3 + a
        n = self.visits[i]
        table = _alpha_table(self.rules.alpha_start, self.rules.alpha_decay, self.rules.alpha_min)
        q[i] += scale * (table[n] if n < len(table) else self.rules.alpha_min) * (target - q[i])
        if real:
            self.visits[i] = n + 1

    def greedy_multiplier(self, bucket: int) -> int:
        m = self.rules.bet_multipliers
        return m[-1] if self.bet_estimate(bucket) > 0 else m[0]

    def bet_estimate(self, bucket: int) -> float:
        """Profit per unit bet in this bucket: the running average, shrunk toward the cautious prior."""
        r, n = self.rules, self.bet_counts[bucket]
        return (r.bet_prior * r.bet_prior_hands + self.bet_values[bucket] * n) / (r.bet_prior_hands + n)

    def choose_multiplier(self, bucket: int) -> int:
        # No exploration needed: every hand in a bucket updates its one estimate, whatever the bet.
        return self.greedy_multiplier(bucket)

    def remember(self, transition: tuple[int, int, float, int], capacity: int) -> None:
        buf = self.replay
        if len(buf) < capacity:
            buf.append(transition)
        else:
            self.replay_pos %= len(buf)
            buf[self.replay_pos] = transition
            self.replay_pos += 1

    def play(self, bankroll_cents: int, n_hands: int, unit_cents: int, min_bet_cents: int,
             ram: int = 0, gpu: int = 0) -> HandsResult:
        """Play up to n_hands, stopping when the cash can't cover the table minimum."""
        rules = self.rules
        if self.shoe is None:
            self.shoe = Shoe(rules, self.rng)
        shoe = self.shoe
        capacity = rules.replay_capacity(ram)
        counting = ram >= rules.bet_unlock_ram
        n_replay = (1 + gpu) * rules.replay_batch
        replay_scale = rules.replay_weight / n_replay
        res = HandsResult()
        for _ in range(n_hands):
            if bankroll_cents < min_bet_cents:
                break
            if shoe.needs_shuffle():
                shoe.shuffle()
            bucket = bucket_index(shoe.true_count) if counting else None
            mult = self.choose_multiplier(bucket) if counting else 1
            bet = min(unit_cents * mult, bankroll_cents)
            profit, decisions = play_hand(shoe, self.choose_action, rules, can_double=bankroll_cents >= 2 * bet)
            last = len(decisions) - 1
            for i, (s, a) in enumerate(decisions):
                t = (s, a, profit, -1) if i == last else (s, a, 0.0, decisions[i + 1][0])
                self.learn(*t)
                self.remember(t, capacity)
            if self.replay:
                buf, n = self.replay, len(self.replay)
                for _ in range(n_replay):
                    self.learn(*buf[int(self._rand() * n)], False, replay_scale)
            if bucket is not None:
                self.bet_counts[bucket] += 1
                step = max(1.0 / self.bet_counts[bucket], rules.bet_alpha_min)
                self.bet_values[bucket] += (profit - self.bet_values[bucket]) * step
            self.last_bucket = bucket
            self.hands += 1
            self.epsilon = max(self.min_epsilon, self.epsilon * self.decay)
            cents = round(profit * bet)
            wager = bet * (2 if decisions and decisions[-1][1] == DOUBLE else 1)
            bankroll_cents += cents
            res.hands += 1
            res.wagered_cents += wager
            res.profit_cents += cents
            res.returns.append(round(1 + cents / wager, 4))
        return res

    def agreement(self) -> float:
        return agreement(self.q, self.rules)

    @classmethod
    def new(cls, rules: Rules, rng: np.random.Generator | None = None, seed: int | None = None) -> "BlackjackAgent":
        """A new agent as the game makes it: blackjack exploration settings and the pretrained play table."""
        agent = cls(epsilon=rules.epsilon_start, decay=rules.epsilon_decay, min_epsilon=rules.epsilon_min,
                    rules=rules, rng=rng, seed=seed)
        table = load_pretrained(rules)
        if table is not None:
            agent.q = table.q.tolist()
            agent.visits = table.visits.tolist()
        return agent

    def greedy_grid(self) -> dict[str, list[list[str]]]:
        """First-decision choices for the page: rows of totals, columns of upcards 2..A."""
        letter = "HSD"
        hard = [[letter[self.greedy(state_index(t, u, False), True)] for u in UPCARDS] for t in range(5, 21)]
        soft = [[letter[self.greedy(state_index(t, u, True), True)] for u in UPCARDS] for t in range(13, 21)]
        return {"hard": hard, "soft": soft}

    def to_state(self) -> dict[str, Any]:
        return {
            "epsilon": self.epsilon,
            "decay": self.decay,
            "min_epsilon": self.min_epsilon,
            "hands": self.hands,
            "q": [round(v, 5) for v in self.q],
            "visits": list(self.visits),
            "bet_values": [round(v, 6) for v in self.bet_values],
            "bet_counts": list(self.bet_counts),
        }

    @classmethod
    def from_state(cls, state: dict[str, Any], rng: np.random.Generator | None = None,
                   rules: Rules | None = None) -> "BlackjackAgent":
        agent = cls(epsilon=float(state["epsilon"]), decay=float(state["decay"]),
                    min_epsilon=float(state["min_epsilon"]), rules=rules or load_rules(), rng=rng)
        agent.hands = int(state.get("hands", 0))
        q = state.get("q")
        if q and len(q) == N_STATES * 3:
            agent.q = [float(v) for v in q]
        visits = state.get("visits")
        if visits and len(visits) == N_STATES * 3:
            agent.visits = [int(v) for v in visits]
        agent.bet_values = [float(v) for v in state.get("bet_values", agent.bet_values)]
        agent.bet_counts = [int(v) for v in state.get("bet_counts", agent.bet_counts)]
        return agent


def basic_grid(h17: bool = False) -> dict[str, list[list[str]]]:
    first, _ = basic_tables(h17)
    letter = "HSD"
    return {
        "hard": [[letter[first[state_index(t, u, False)]] for u in UPCARDS] for t in range(5, 21)],
        "soft": [[letter[first[state_index(t, u, True)]] for u in UPCARDS] for t in range(13, 21)],
    }
