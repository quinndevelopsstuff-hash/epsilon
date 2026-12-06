import numpy as np

import pytest

from app.config import load_game_config
from app.pacing import (DEFAULT_ORDER, best_upgrade, check_order, model_income, run_seeds, simulate, stage2_orders,
                        with_overrides)
from app.shop import check_purchase, stage1_cleared, stage2_cleared

CFG = load_game_config()


def test_stage1_pacing_over_100_seeds():
    """Target: median time to clear Stage 1 is 36-44 minutes, and the 10th-90th percentile range is inside 30-52."""
    report = run_seeds(range(100))
    assert np.isfinite(report.clear_minutes).all(), "every seed should clear Stage 1"
    assert 36 <= report.median <= 44, report.median
    assert round(report.median, 1) == 39.9  # unchanged since Phase 2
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


# ---- Stage 2 (Phase 3) -------------------------------------------------------------------------
# Targets that are met are normal tests. The pace target (72-88 min) and the necessity check are not
# met with cautious betting; DESIGN.md has the measurements and options. They stay as strict expected
# failures, so a change that meets them shows up as an XPASS error and the marker can be removed.

@pytest.fixture(scope="module")
def stage2_report():
    return run_seeds(range(100), stage2=True)


@pytest.fixture(scope="module")
def slots_only_report():
    return run_seeds(range(100), stage2=True, slots_only=True)


@pytest.fixture(scope="module")
def no_ram_gpu_report():
    """RAM and GPU bought as usual (they're needed for the clear) but with no effect."""
    cfg = with_overrides(CFG, bj_set={"ram_gpu_effects": False})
    return run_seeds(range(100), cfg=cfg, stage2=True)


def test_stage1_is_the_same_when_the_bot_goes_on_to_stage2(stage2_report):
    assert round(stage2_report.median, 1) == 39.9
    stage1_only = run_seeds(range(10))
    assert [r.clear_seconds for r in stage1_only.runs] == [r.clear_seconds for r in stage2_report.runs[:10]]


def test_stage2_measured_pacing(stage2_report):
    """What the shipped settings give (DESIGN.md): every seed clears, median about 127 minutes. Slots have
    one seat, and blackjack agents bet cautiously (owner decision, Dec 6, 2026): they sit out counts the
    bet table expects to lose and never bet more than 5% of cash above 1x."""
    m = stage2_report.stage2_minutes
    assert np.isfinite(m).all()
    med, p10, p90 = stage2_report.stage2_stats()
    assert 115 <= med <= 140, med
    first = stage2_report.runs[0].stage2_purchases
    assert first[0].seconds < 300  # Stage 2 shopping starts within minutes of the clear


def test_stage2_resets_in_at_most_half_the_runs(stage2_report):
    """The user's target, met: 25% of runs use Reset in Stage 2 (it was 100% with full bets on 1 seat)."""
    assert stage2_report.stage2_reset_share <= 0.5, stage2_report.stage2_reset_share


@pytest.mark.xfail(strict=True, reason="cautious betting (owner decision, Dec 6, 2026) gives a median of about "
                   "127 min; the bets that reach 72-88 min make every run reset. See DESIGN.md for the options")
def test_stage2_pacing_target(stage2_report):
    med, p10, p90 = stage2_report.stage2_stats()
    assert 72 <= med <= 88 and p10 >= 60 and p90 <= 105
    assert stage2_report.stage2_reset_share <= 0.5


def test_slots_only_run_matches_the_brief_arithmetic(slots_only_report):
    """1 agent x $3 x 5.75 spins/s x 0.155 = about $2.70/s; the farm agents wait (no table), so about
    two hours for the Stage 2 prices."""
    med, _, _ = slots_only_report.stage2_stats()
    assert 120 <= med <= 140, med
    assert all(r.bj_profit_cents == 0 for r in slots_only_report.runs)
    incomes = [r.stage2_purchases[0].measured_income for r in slots_only_report.runs]
    assert 2.4 <= np.median(incomes) <= 3.0, np.median(incomes)


@pytest.mark.xfail(strict=True, reason="blackjack earns about break-even with cautious bets, so slots alone "
                   "clear about as fast (1.02x); see DESIGN.md")
def test_necessity_check(stage2_report, slots_only_report):
    normal, alone = stage2_report.stage2_stats()[0], slots_only_report.stage2_stats()[0]
    assert not np.isfinite(alone) or alone >= 1.5 * normal


def test_stage2_orders_are_legal_and_complete():
    orders = stage2_orders(CFG)
    assert DEFAULT_ORDER in orders
    for order in orders.values():
        check_order(CFG, order)
        assert len(order) == sum(u.max_level for u in CFG.econ.stage2_upgrades)
    with pytest.raises(ValueError):
        check_order(CFG, ["ram"] + orders[DEFAULT_ORDER])


def test_bot_stage2_purchases_are_legal():
    run = simulate(seed=5, stage2=True)
    assert run.stage2_seconds is not None
    levels = {u.name: u.max_level for u in CFG.econ.upgrades}
    for p in run.stage2_purchases:
        assert check_purchase(CFG.econ, levels, 10**12, p.name).ok, (p, levels)
        levels[p.name] = levels.get(p.name, 0) + 1
        assert levels[p.name] == p.level
    assert stage2_cleared(CFG.econ, levels)


def test_ram_and_gpu_matter(stage2_report, no_ram_gpu_report):
    """The user's target, met: with RAM and GPU bought but without their effects (no count, no practice
    hands) the median is at least 10% slower (measured 1.25x: 159 vs 127 minutes, and 99% of runs reset)."""
    normal, bare = stage2_report.stage2_stats()[0], no_ram_gpu_report.stage2_stats()[0]
    assert not np.isfinite(bare) or bare >= 1.1 * normal, (normal, bare)
