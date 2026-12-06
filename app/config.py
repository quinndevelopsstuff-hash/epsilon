"""Settings, read from the environment and (as a fallback) from the repo's .env file."""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path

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
    def payout_cents_per_dollar(self) -> int:
        return round(self.payout * 100)


@dataclass(frozen=True)
class GameConfig:
    machines: tuple[Machine, ...]
    bet_cents: int = 100
    spins_per_tick: int = 10
    starting_bankroll_cents: int = 10000
    # Epsilon-greedy schedule.
    epsilon_start: float = 0.50
    epsilon_decay: float = 0.9995
    epsilon_min: float = 0.05
    # Learning curve: rolling window and how often to record a point.
    rolling_window: int = 500
    curve_every_spins: int = 100
    curve_max_points: int = 600

    def payout_cents(self, machine_index: int) -> int:
        """Cents paid on a win at this machine for one bet (bet included)."""
        return round(self.machines[machine_index].payout * self.bet_cents)


def load_game_config(path: Path = Path(__file__).with_name("machines.json")) -> GameConfig:
    data = json.loads(path.read_text())
    machines = tuple(Machine(int(m["id"]), float(m["win_chance"]), float(m["payout"])) for m in data["machines"])
    agent = data.get("agent", {})
    defaults = GameConfig(machines=machines)
    return GameConfig(
        machines=machines,
        bet_cents=int(data.get("bet_cents", 100)),
        spins_per_tick=int(data.get("spins_per_tick", 10)),
        starting_bankroll_cents=int(data.get("starting_bankroll_cents", 10000)),
        epsilon_start=float(agent.get("epsilon_start", defaults.epsilon_start)),
        epsilon_decay=float(agent.get("epsilon_decay", defaults.epsilon_decay)),
        epsilon_min=float(agent.get("epsilon_min", defaults.epsilon_min)),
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
