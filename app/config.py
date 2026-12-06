"""Settings, read from the environment and (as a fallback) from the repo's .env file."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .blackjack import Rules

ROOT = Path(__file__).resolve().parent.parent

DEFAULT_PORT = 8765
DEFAULT_DB_PATH = "./data/epsilon.db"


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """Minimal .env reader: KEY=VALUE lines. Real environment variables win."""
    if not path.is_file():
        return
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        value = value.strip().strip('"').strip("'")
        os.environ.setdefault(key.strip(), value)


def resolve_db_path(value: str) -> Path:
    p = Path(value).expanduser()
    return p if p.is_absolute() else (ROOT / p).resolve()


@dataclass(frozen=True)
class Machine:
    id: int
    win_chance: float
    payout: float

    @property
    def expected_return(self) -> float:
        """True return per $1 bet."""
        return self.win_chance * self.payout


@dataclass(frozen=True)
class Upgrade:
    name: str
    label: str
    max_level: int
    base_cost: int  # dollars; level n+1 costs round(base_cost * cost_growth ** n)


@dataclass(frozen=True)
class Economy:
    """Stage 1 economy. The pacing bot (python -m app.pacing) checks these numbers.

    Tunable for pacing: ticks_per_second, base_spins_per_tick, spins_per_cpu_level, base_bet_cents,
    bet_step_cents. Fixed by design: upgrade costs, cost_growth. reserve_bets is a design rule (50 bets).
    """
    upgrades: tuple[Upgrade, ...]
    ticks_per_second: float = 1.0
    base_spins_per_tick: float = 3.0
    spins_per_cpu_level: float = 1.0
    base_bet_cents: int = 100
    bet_step_cents: int = 25
    starting_bankroll_cents: int = 10000
    cost_growth: float = 1.15
    reserve_bets: int = 50            # a purchase must leave cash >= reserve_bets * current bet
    cpu_cap_over_power: int = 2       # CPU level <= this + Power level
    second_agent_power: int = 3       # Power level needed for the second agent
    explore_floor_min: float = 0.01
    explore_floor_max: float = 0.30
    away_speed: float = 0.5           # away players' agents play at this fraction of full speed
    active_window_seconds: float = 120.0
    catchup_cap_seconds: float = 8 * 3600.0
    # Stage 2 (Phase 3).
    stage2_upgrades: tuple[Upgrade, ...] = ()
    slots_seats: int = 1              # at most this many agents on slots once Stage 2 opens
    slots_max_bet_cents: int = 300    # a slots bet never exceeds the Stage 1 maximum
    bet2_base_cents: int = 300        # blackjack bet unit = base + step * Bet size II level
    bet2_step_cents: int = 25
    gpu_cap_over_power2: int = 2      # GPU level <= this + Power II level
    max_agents: int = 6

    def upgrade(self, name: str) -> Upgrade:
        for u in self.upgrades + self.stage2_upgrades:
            if u.name == name:
                return u
        raise KeyError(name)

    @property
    def all_upgrades(self) -> tuple[Upgrade, ...]:
        return self.upgrades + self.stage2_upgrades

    @property
    def tick_seconds(self) -> float:
        """Game seconds per tick."""
        return 1.0 / self.ticks_per_second


@dataclass(frozen=True)
class GameConfig:
    machines: tuple[Machine, ...]
    economy: Economy | None = None
    bet_cents: int = 100                  # base bet, before Bet size upgrades
    starting_bankroll_cents: int = 10000
    # Epsilon-greedy schedule.
    epsilon_start: float = 0.50
    epsilon_decay: float = 0.9995
    epsilon_min: float = 0.05             # default exploration floor
    # Learning curve: rolling window and how often to record a point.
    rolling_window: int = 500
    curve_every_spins: int = 100
    curve_max_points: int = 600
    blackjack: "Rules | None" = None      # app/blackjack.json

    @property
    def bj(self) -> "Rules":
        assert self.blackjack is not None, "GameConfig loaded without blackjack rules"
        return self.blackjack

    @property
    def econ(self) -> Economy:
        assert self.economy is not None, "GameConfig loaded without an economy"
        return self.economy

    def payout_cents(self, machine_index: int, bet_cents: int | None = None) -> int:
        """Cents paid on a win at this machine for one bet (bet included)."""
        return round(self.machines[machine_index].payout * (bet_cents or self.bet_cents))

    @property
    def best_return(self) -> float:
        return max(m.expected_return for m in self.machines)

    @property
    def mean_return(self) -> float:
        return sum(m.expected_return for m in self.machines) / len(self.machines)


HERE = Path(__file__).resolve().parent


def _upgrades(items: list[dict]) -> tuple[Upgrade, ...]:
    return tuple(Upgrade(u["name"], u["label"], int(u["max_level"]), int(u["base_cost"])) for u in items)


def load_economy(path: Path = HERE / "economy.json") -> Economy:
    data = json.loads(path.read_text())
    fields = {k: v for k, v in data.items() if k not in ("upgrades", "stage2_upgrades") and not k.startswith("_")}
    return Economy(upgrades=_upgrades(data["upgrades"]), stage2_upgrades=_upgrades(data.get("stage2_upgrades", [])),
                   **fields)


def load_game_config(path: Path = HERE / "machines.json", economy_path: Path = HERE / "economy.json",
                     blackjack_path: Path = HERE / "blackjack.json") -> GameConfig:
    from .blackjack import load_rules
    data = json.loads(path.read_text())
    machines = tuple(Machine(int(m["id"]), float(m["win_chance"]), float(m["payout"])) for m in data["machines"])
    agent = data.get("agent", {})
    econ = load_economy(economy_path)
    defaults = GameConfig(machines=machines)
    return GameConfig(
        machines=machines,
        economy=econ,
        bet_cents=econ.base_bet_cents,
        starting_bankroll_cents=econ.starting_bankroll_cents,
        epsilon_start=float(agent.get("epsilon_start", defaults.epsilon_start)),
        epsilon_decay=float(agent.get("epsilon_decay", defaults.epsilon_decay)),
        epsilon_min=float(agent.get("epsilon_min", defaults.epsilon_min)),
        blackjack=load_rules(blackjack_path),
    )


@dataclass
class Settings:
    secret_key: str
    invite_code: str
    port: int = DEFAULT_PORT
    db_path: Path = field(default_factory=lambda: resolve_db_path(DEFAULT_DB_PATH))
    game_speed: float = 1.0

    @classmethod
    def from_env(cls) -> "Settings":
        load_dotenv()
        speed = float(os.environ.get("GAME_SPEED", "1.0"))
        if speed <= 0:
            raise ValueError("GAME_SPEED must be greater than 0")
        return cls(
            secret_key=os.environ.get("SECRET_KEY", ""),
            invite_code=os.environ.get("INVITE_CODE", ""),
            port=int(os.environ.get("PORT", DEFAULT_PORT)),
            db_path=resolve_db_path(os.environ.get("DB_PATH", DEFAULT_DB_PATH)),
            game_speed=speed,
        )
