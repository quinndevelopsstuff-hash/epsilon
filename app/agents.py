"""Agents that gamble for the player.

Every agent follows the same small interface so later agents (a Q-learning
blackjack agent, a manager...) can slot in beside the bandit:

    choose()               -> action index
    update(action, reward) -> learn from one result
    to_state() / from_state(state, rng) -> JSON-safe snapshot for SQLite
"""
from __future__ import annotations

from typing import Any, ClassVar

import numpy as np

AGENT_TYPES: dict[str, type["Agent"]] = {}


def register(cls: type["Agent"]) -> type["Agent"]:
    AGENT_TYPES[cls.kind] = cls
    return cls


class Agent:
    kind: ClassVar[str] = "base"

    def __init__(self, rng: np.random.Generator | None = None, seed: int | None = None):
        self.rng = rng if rng is not None else np.random.default_rng(seed)

    def choose(self) -> int:
        raise NotImplementedError

    def update(self, action: int, reward: float) -> None:
        raise NotImplementedError

    def to_state(self) -> dict[str, Any]:
        raise NotImplementedError

    @classmethod
    def from_state(cls, state: dict[str, Any], rng: np.random.Generator | None = None) -> "Agent":
        raise NotImplementedError


def agent_from_state(kind: str, state: dict[str, Any], rng: np.random.Generator | None = None) -> Agent:
    return AGENT_TYPES[kind].from_state(state, rng)


@register
class EpsilonGreedyAgent(Agent):
    """Multi-armed bandit: exploit the best running average, explore with probability epsilon."""

    kind = "epsilon_greedy"

    def __init__(
        self,
        n_arms: int,
        epsilon: float = 0.50,
        decay: float = 0.9995,
        min_epsilon: float = 0.05,
        rng: np.random.Generator | None = None,
        seed: int | None = None,
    ):
        super().__init__(rng=rng, seed=seed)
        if n_arms < 1:
            raise ValueError("need at least one arm")
        self.n_arms = n_arms
        self.epsilon = float(epsilon)
        self.decay = float(decay)
        self.min_epsilon = float(min_epsilon)
        self.counts = np.zeros(n_arms, dtype=np.int64)
        self.values = np.zeros(n_arms, dtype=np.float64)  # running average reward per arm

    def choose(self) -> int:
        if self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_arms))
        best = np.flatnonzero(self.values == self.values.max())
        return int(best[0] if len(best) == 1 else self.rng.choice(best))  # break ties at random

    def update(self, action: int, reward: float) -> None:
        self.counts[action] += 1
        self.values[action] += (reward - self.values[action]) / self.counts[action]
        self.epsilon = max(self.min_epsilon, self.epsilon * self.decay)

    def greedy_action(self) -> int:
        return int(np.argmax(self.values))

    def to_state(self) -> dict[str, Any]:
        return {
            "n_arms": self.n_arms,
            "epsilon": self.epsilon,
            "decay": self.decay,
            "min_epsilon": self.min_epsilon,
            "counts": self.counts.tolist(),
            "values": self.values.tolist(),
        }

    @classmethod
    def from_state(cls, state: dict[str, Any], rng: np.random.Generator | None = None) -> "EpsilonGreedyAgent":
        agent = cls(
            n_arms=int(state["n_arms"]),
            epsilon=float(state["epsilon"]),
            decay=float(state["decay"]),
            min_epsilon=float(state["min_epsilon"]),
            rng=rng,
        )
        agent.counts = np.asarray(state["counts"], dtype=np.int64)
        agent.values = np.asarray(state["values"], dtype=np.float64)
        return agent
