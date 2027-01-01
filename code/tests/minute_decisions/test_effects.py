"""The method finds effects that exist and is not fooled by the two traps in this data."""
import numpy as np
import pytest

from minute_decisions import effects as E


def test_binary_choice_recovers_an_effect_that_depends_on_the_situation():
    rng = np.random.default_rng(0)
    match = np.repeat(np.arange(4000), 10)
    ctx = rng.normal(size=(len(match), 2)).astype(np.float32)
    p = 1 / (1 + np.exp(-ctx[:, 0]))                       # the choice follows the situation
    taken = (rng.random(len(p)) < p).astype(np.float32)
    effect = 0.3 * ctx[:, 1]
    hat = ctx[:, 0] + p * effect                           # E[y | situation]
    y = ctx[:, 0] + taken * effect + rng.normal(size=len(p)) * 0.5
    r = E.binary_choice(taken, p, y, hat, match, ctx, ["a", "b"], split=(ctx[:, 1], [0]))
    assert abs(r["average_effect"]["mean"]) < 0.02
    assert [b["effect"] for b in r["bands"]] == pytest.approx([-0.24, 0.24], abs=0.03)
    assert dict((n, w) for n, w, _ in r["largest_weights"])["b"] == pytest.approx(0.3, abs=0.03)
    assert r["beats_one_rule_for_all"]["low"] > 0.08       # E|0.3 z| is 0.24, half of it beats a fixed rule


def test_a_choice_that_does_nothing_earns_nothing():
    rng = np.random.default_rng(1)
    match = np.repeat(np.arange(4000), 10)
    ctx = rng.normal(size=(len(match), 2)).astype(np.float32)
    p = np.full(len(match), 0.4)
    taken = (rng.random(len(p)) < p).astype(np.float32)
    y = ctx[:, 0] + rng.normal(size=len(p)) * 0.5
    r = E.binary_choice(taken, p, y, ctx[:, 0].astype(float), match, ctx, ["a", "b"])
    assert abs(r["average_effect"]["mean"]) < 4 * r["average_effect"]["se"]
    assert r["clear_share"] == 0
    assert r["held_out_r2_gain"]["low"] <= 0


def test_sharing_deaths_removes_the_survivor_head_start():
    """Recalling helps only by getting out of danger sooner. The raw comparison
    makes it look far better, because nobody recalls after dying."""
    rng = np.random.default_rng(2)
    n = 400_000
    recall_at, death_at = rng.exponential(1 / 0.45, n), rng.exponential(1 / 0.3, n)
    took = (recall_at < 1) & (recall_at < death_at)
    died = (death_at < 1) & ~took
    y = -1.0 * died + rng.normal(size=n) * 0.1
    plan, p_plan = E.planned(took, died, np.full(n, took.mean()), np.full(n, died.mean()))
    would = recall_at < 1                                  # what the plan really was
    gap = lambda a: y[a].mean() - y[~a].mean()
    assert p_plan.mean() == pytest.approx(would.mean(), abs=0.01)
    assert gap(plan > 0) == pytest.approx(gap(would), abs=0.01)
    assert gap(took) > gap(would) + 0.05
