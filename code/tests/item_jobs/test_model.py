"""The estimator finds effects that exist and stays quiet about ones that don't."""
import numpy as np
import pytest

from item_jobs.evaluate import choice_report
from item_jobs.extract import CONTEXT
from item_jobs.jobs import JOB_INDEX
from item_jobs.model import Habits, JobModel, rate

DAMAGE, ARMOR, MR = JOB_INDEX["damage"], JOB_INDEX["armor"], JOB_INDEX["mr"]
AD, AHEAD = CONTEXT.index("enemy_physical_share"), CONTEXT.index("ahead")


def world(effect: float, games: int = 3000, seed: int = 0) -> dict:
    """Armor beats MR into physical damage, by `effect` logits per sd.

    Players who are ahead buy damage more often, so a naive comparison would
    credit damage for leads it didn't create.
    """
    rng = np.random.default_rng(seed)
    n = games * 10
    game = np.repeat(np.arange(games), 10)
    ctx = rng.normal(size=(n, len(CONTEXT)))
    pull = np.stack([ctx[:, AHEAD], ctx[:, AD] * 0.5, -ctx[:, AD] * 0.5], 1) + rng.gumbel(size=(n, 3))
    job = np.array([DAMAGE, ARMOR, MR])[pull.argmax(1)]
    after = ctx[:, AHEAD] + rng.normal(size=games)[game] * 0.4 + rng.normal(size=n) * 0.6
    after += effect * ctx[:, AD] * ((job == ARMOR) * 1.0 - (job == MR))
    return {
        "match": np.array([f"G{g}" for g in game]),
        "player": np.array([f"P{i}" for i in range(n)]),
        "champion": rng.choice(["A", "B", "C"], n), "item": job + 3000, "job": job,
        "slot": rng.integers(0, 2, n), "role": rng.integers(0, 2, n),
        "before": ctx[:, AHEAD], "after": after,
        "lane_gold": np.zeros(n), "own_gold": np.zeros(n), "level": np.zeros(n), "context": ctx,
    }


def test_recovers_a_planted_effect():
    t = world(0.3)
    m = JobModel.fit(t)
    ctx = np.zeros(len(CONTEXT))
    ctx[AD] = 1.5
    mean, _ = m.effects(0, ctx)
    assert mean[ARMOR] - mean[MR] == pytest.approx(0.9, abs=0.2)
    assert abs(mean[DAMAGE] - (mean[ARMOR] + mean[MR]) / 2) < 0.12  # the lead is not credited


def test_names_the_better_job_only_when_it_matters():
    t = world(0.3)
    m, h = JobModel.fit(t), Habits.fit(t)
    ctx = np.zeros(len(CONTEXT))
    ctx[AD] = 1.5
    args = dict(champion="A", role=0, slot=0)
    assert rate(m, h, context=ctx, job=MR, **args)["best"] == "armor"
    assert rate(m, h, context=ctx, job=ARMOR, **args)["verdict"] == "close"
    assert rate(m, h, context=np.zeros(len(CONTEXT)), job=MR, **args)["verdict"] == "close"
    assert rate(m, h, context=ctx, job=JOB_INDEX["health"], **args)["verdict"] == "thin"


def test_no_effect_gives_almost_no_clear_verdicts():
    r = choice_report(world(0.0, games=800))
    assert r["verdicts"]["clear"] / r["rated"] < 0.01
    assert r["policy_gain_90"][0] < 0.02
