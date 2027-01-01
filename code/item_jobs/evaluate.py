"""How far the advice can be trusted. Every number is on games held out of the fit."""
from __future__ import annotations

import numpy as np

from .extract import Game
from .jobs import JOBS
from .model import (FOLDS, Habits, JobModel, action, fold_of, rate, sigmoid,
                    situation)


def value_report(games: list[Game], held_out: list[np.ndarray]) -> dict:
    p = sigmoid(np.concatenate(held_out))
    y = np.concatenate([np.full(len(g.minutes), float(g.blue_won)) for g in games])
    m = np.concatenate([g.minutes for g in games])

    def ece(sel):
        b = np.minimum((p[sel] * 10).astype(int), 9)
        return sum(abs(p[sel][b == k].mean() - y[sel][b == k].mean()) * (b == k).mean()
                   for k in range(10) if (b == k).any())

    def auc(sel):
        order = np.argsort(p[sel])
        rank = np.empty(len(order)); rank[order] = np.arange(1, len(order) + 1)
        pos = y[sel] == 1
        return (rank[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / (pos.sum() * (~pos).sum())

    out = {"overall": {"ece": ece(p >= 0), "auc": auc((p >= 0) & (m >= 1))}}
    for lo in range(5, 35, 5):
        sel = (m >= lo) & (m < lo + 5)
        if sel.sum() > 200:
            out[f"{lo}-{lo + 5} min"] = {"ece": ece(sel), "auc": auc(sel)}
    return out


MAX_RATED = 100_000  # rating is per decision and slow; this many is plenty


def choice_report(t: dict, seed: int = 0) -> dict:
    """Fit on four fifths of games, rate and score the remaining fifth, five times."""
    folds = fold_of(t["match"])
    unseen = np.zeros(len(folds), dtype=bool)  # player has no game in the training folds
    n = len(t["job"])
    verdicts = np.full(n, "", dtype=object)
    gain, base, dr, half = np.zeros(n), np.zeros(n), np.full(n, np.nan), []
    for k in range(FOLDS):
        tr, te = folds != k, folds == k
        if not te.any():
            continue
        train = {key: v[tr] for key, v in t.items()}
        test = {key: v[te] for key, v in t.items()}
        unseen[te] = ~np.isin(test["player"], train["player"])
        model, habits = JobModel.fit(train, seed), Habits.fit(train)

        # Does knowing the choice predict the outcome better than the board alone?
        champs = {c: i for i, c in enumerate(sorted(set(train["champion"])))}
        xtr, xte = (situation(s, model.z(s["context"]), champs) for s in (train, test))
        atr, ate = (action(s["job"], s["role"], model.z(s["context"])) for s in (train, test))
        w = np.linalg.solve(xtr.T @ xtr + 20 * np.eye(xtr.shape[1]),
                            xtr.T @ np.column_stack([train["after"], atr]))
        res = np.column_stack([test["after"], ate]) - xte @ w
        base[te], gain[te] = res[:, 0] ** 2, res[:, 0] ** 2 - (res[:, 0] - res[:, 1:] @ model.theta) ** 2

        rows = np.flatnonzero(te)
        picked = np.random.default_rng(seed).permutation(len(rows))[:MAX_RATED // FOLDS]
        for i in picked:
            row = rows[i]
            c = test["context"][i]
            r = rate(model, habits, champion=test["champion"][i], role=test["role"][i],
                     slot=test["slot"][i], context=c, job=test["job"][i])
            verdicts[row] = r["verdict"]
            supported = [o for o in r["options"] if o["supported"]]
            if len(supported) < 2:
                continue
            # Doubly robust value of always taking the top-rated job.
            top = JOBS.index(max(supported, key=lambda o: o["effect"])["job"])
            mean, _ = model.effects(test["role"][i], c)
            share = habits.share(test["champion"][i], test["role"][i], test["slot"][i])
            taken = test["job"][i]
            leftover = res[i, 0] - res[i, 1:] @ model.theta
            dr[row] = mean[top] - mean[taken] + ((leftover / share[top] if taken == top else 0) - leftover)
    ok = ~np.isnan(dr)
    _, game = np.unique(t["match"][ok], return_inverse=True)
    sums, counts = np.bincount(game, dr[ok]), np.bincount(game)
    rng = np.random.default_rng(seed)
    boots = [sums[i].sum() / counts[i].sum()
             for i in (rng.integers(0, len(sums), len(sums)) for _ in range(500))]
    _, g_all = np.unique(t["match"], return_inverse=True)
    gs, bs = np.bincount(g_all, gain), np.bincount(g_all, base)
    r2 = [gs[i].sum() / bs[i].sum()
          for i in (rng.integers(0, len(gs), len(gs)) for _ in range(500))]
    return {
        "decisions": n,
        "rated": int((verdicts != "").sum()),
        "choice_r2": float(gain.sum() / base.sum()),
        "choice_r2_90": [float(np.quantile(r2, q)) for q in (0.05, 0.95)],
        "unseen_players": {
            "decisions": int(unseen.sum()),
            "choice_r2": float(gain[unseen].sum() / base[unseen].sum()) if unseen.any() else None,
        },
        "policy_gain_logits": float(dr[ok].mean()),
        "policy_gain_90": [float(np.quantile(boots, q)) for q in (0.05, 0.95)],
        "verdicts": {v: int((verdicts == v).sum()) for v in ("clear", "close", "thin")},
    }


def placebo(t: dict, seed: int = 0) -> dict:
    """Shuffle who picked what among the same role and item slot.

    The choice then carries no information, so any "clear" verdict is false.
    """
    rng = np.random.default_rng(seed)
    fake = dict(t, job=t["job"].copy())
    key = t["role"] * 10 + t["slot"]
    for k in np.unique(key):
        rows = np.flatnonzero(key == k)
        fake["job"][rows] = t["job"][rng.permutation(rows)]
    return choice_report(fake, seed)


def smallest_visible_gap(model: JobModel, t: dict) -> dict:
    """Half-width of a typical 80% interval between two jobs, in log-odds."""
    mid = np.median(t["context"], 0)
    _, d = model.effects(3, mid)
    return {f"{a} vs {b}": float(np.quantile(d[:, JOBS.index(a)] - d[:, JOBS.index(b)], 0.9)
                                             - np.quantile(d[:, JOBS.index(a)] - d[:, JOBS.index(b)], 0.1)) / 2
            for a, b in [("damage", "pen"), ("damage", "mr"), ("pen", "antiheal"), ("armor", "mr")]}
