import numpy as np

from app.config import load_game_config
from app.pacing import best_upgrade, model_income, run_seeds, simulate
from app.shop import check_purchase, stage1_cleared

CFG = load_game_config()


def test_stage1_pacing_over_100_seeds():
    """Target: median time to clear Stage 1 is 36-44 minutes, and the 10th-90th percentile range is inside 30-52."""
    report = run_seeds(range(100))
    assert np.isfinite(report.clear_minutes).all(), "every seed should clear Stage 1"
    assert 36 <= report.median <= 44, report.median
    assert report.p10 >= 30 and report.p90 <= 52, (report.p10, report.p90)
    # The 50-bet reserve keeps most runs from going broke (it was 95% of runs with a 20-bet reserve).
    assert report.reset_share <= 0.5, report.reset_share


def test_bot_only_makes_legal_purchases():
    run = simulate(seed=3)
    assert run.clear_seconds is not None
    levels: dict[str, int] = {}
    for p in run.purchases:
        check = check_purchase(CFG.econ, levels, 10**12, p.name)
        assert check.ok, (p, levels)  # requirements were met at the time
        levels[p.name] = levels.get(p.name, 0) + 1
        assert levels[p.name] == p.level
    assert stage1_cleared(CFG.econ, levels)
    assert len(run.purchases) == sum(u.max_level for u in CFG.econ.upgrades)


def test_payback_prefers_income():
    assert model_income(CFG, {"second_agent": 1}, 0.05) == 2 * model_income(CFG, {}, 0.05)
    assert best_upgrade(CFG, {}, 0.05) == "cpu"
    assert best_upgrade(CFG, {"power": 3, "cpu": 5}, 0.05) == "second_agent"
