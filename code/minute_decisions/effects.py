"""Does the choice move win chance, beyond what the situation already explains?

Same logic as item_jobs: predict the outcome and the choice from the situation
on other games, then compare what is left over. Whole games are held out and
resampled, because one game's minutes share its result.
"""
from __future__ import annotations

import numpy as np

FOLDS = 5
LOGIT_CAP = 3.0          # about 95%; also the value of a game that ended
SUPPORT = 0.05           # an option comparable players take less often isn't rated
MIN_GAP = 0.25           # log-odds that make a "clear" moment, from the rating spec
DRAWS = 200


def folds_of(match: np.ndarray, seed: int = 0) -> np.ndarray:
    """One fold per game."""
    return np.random.default_rng(seed).permutation(match.max() + 1)[match] % FOLDS


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def calibration(p: np.ndarray, y: np.ndarray) -> dict:
    order = np.argsort(p)
    rank = np.empty(len(order))
    rank[order] = np.arange(1, len(order) + 1)
    pos = y.astype(bool)
    auc = (rank[pos].sum() - pos.sum() * (pos.sum() + 1) / 2) / max(1, pos.sum() * (~pos).sum())
    b = np.minimum((p * 10).astype(int), 9)
    ece = sum(abs(p[b == k].mean() - pos[b == k].mean()) * (b == k).mean() for k in range(10) if (b == k).any())
    return {"auc": float(auc), "ece": float(ece)}


def some_games(match: np.ndarray, rows: int, seed: int = 9) -> np.ndarray:
    """Mark whole games at random until about `rows` rows are in."""
    return np.random.default_rng(seed).random(match.max() + 1)[match] < rows / len(match)


def linear_leftover(x: np.ndarray, y: np.ndarray, fold: np.ndarray, penalty: float = 50.0) -> np.ndarray:
    """y minus its ridge prediction from x, always from other games."""
    grams = [((x[fold == k].T @ x[fold == k]).astype(float), (x[fold == k].T @ y[fold == k]).astype(float))
             for k in range(FOLDS)]
    out = np.empty_like(y)
    for k in range(FOLDS):
        xx, xy = (sum(g[i] for j, g in enumerate(grams) if j != k) for i in (0, 1))
        w = np.linalg.solve(xx + penalty * np.eye(len(xx)), xy)
        out[fold == k] = y[fold == k] - x[fold == k] @ w.astype(np.float32)
    return out


def held_out(x: np.ndarray, y: np.ndarray, fold: np.ndarray, *, binary: bool, categorical: list[int],
             use: np.ndarray | None = None, rounds: int = 90) -> np.ndarray:
    """Predict y from the situation, always with a model that never saw the game."""
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    kind = HistGradientBoostingClassifier if binary else HistGradientBoostingRegressor
    out = np.empty(len(y), dtype=np.float32)
    for k in range(FOLDS):
        tr = (fold != k) if use is None else (fold != k) & use
        m = kind(max_iter=rounds, learning_rate=0.1, max_leaf_nodes=48, min_samples_leaf=200,
                 l2_regularization=10.0, categorical_features=categorical, early_stopping=False,
                 random_state=0).fit(x[tr], y[tr])
        te = fold == k
        out[te] = m.predict_proba(x[te])[:, 1] if binary else m.predict(x[te])
    return out


def planned(taken: np.ndarray, died: np.ndarray, p_taken: np.ndarray, p_died: np.ndarray,
            seed: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Undo the head start that survivors get.

    Whoever recalled had to live long enough to do it, so every death lands on
    "stayed" and staying looks worse than it is. Some of those players were about
    to recall. Treat recalling and dying as two clocks that ran at the same time,
    and give a death to "recall" as often as the recall clock would have rung in
    the rest of that minute. Returns the plan (0 or 1) and its probability.
    """
    either = np.clip(p_taken + p_died, 1e-4, 0.98)
    both = -np.log1p(-either)
    rate, risk = both * p_taken / either, np.maximum(both * p_died / either, 1e-6)
    # Average over when the death came: 1 - P(no recall by the end | died at that moment).
    about_to = 1 - np.exp(-rate) * (1 - np.exp(-risk)) / risk / ((1 - np.exp(-both)) / both)
    coin = np.random.default_rng(seed).random(len(taken))
    return np.where(died, coin < about_to, taken).astype(np.float32), 1 - np.exp(-rate)


def resampled(values: np.ndarray, match: np.ndarray, draws: int = 1000, seed: int = 0) -> np.ndarray:
    """Bootstrap the mean of per-decision values by whole games."""
    _, g = np.unique(match, return_inverse=True)
    s, n = np.bincount(g, values), np.bincount(g)
    rng = np.random.default_rng(seed)
    out = np.empty(draws)
    for i in range(draws):
        w = rng.poisson(1.0, len(s))
        out[i] = (w @ s) / (w @ n)
    return out


def summary(values: np.ndarray, match: np.ndarray) -> dict:
    b = resampled(values, match)
    return {"mean": float(values.mean()), "low": float(np.quantile(b, 0.05)),
            "high": float(np.quantile(b, 0.95)), "se": float(b.std())}


class Effects:
    """Leftover outcome = leftover choice x (weights . context), ridge, by block of games."""

    def __init__(self, ry, ra, match, *, penalty: np.ndarray, blocks: int = 400, seed: int = 0):
        """ra: (n, A) leftover choice features, already crossed with the context."""
        b = np.random.default_rng(seed).permutation(match.max() + 1)[match] % blocks
        order = np.argsort(b, kind="stable")
        cuts = np.searchsorted(b[order], np.arange(blocks + 1))
        a = ra.shape[1]
        self.gram, self.cross = np.zeros((blocks, a, a)), np.zeros((blocks, a))
        for i in range(blocks):
            r = order[cuts[i]:cuts[i + 1]]
            m = ra[r].astype(np.float64)
            self.gram[i], self.cross[i] = m.T @ m, m.T @ ry[r]
        self.block, self.blocks, self.penalty = b, blocks, penalty

    def solve(self, weights, scale: float = 1.0) -> np.ndarray:
        g = np.tensordot(weights, self.gram, 1)
        return np.linalg.solve(g + scale * np.diag(self.penalty), weights @ self.cross)

    def tuned(self, inside: np.ndarray, scales=(1, 10, 100, 1000, 1e4, 1e5)) -> float:
        """Pick the shrinkage by held-out fit, using only the blocks in `inside`."""
        ids = np.flatnonzero(inside)
        part = np.arange(len(ids)) % 4

        def loss(s):
            total = 0.0
            for k in range(4):
                tr, te = np.zeros(self.blocks), np.zeros(self.blocks)
                tr[ids[part != k]], te[ids[part == k]] = 1, 1
                w = self.solve(tr, s)
                total += w @ np.tensordot(te, self.gram, 1) @ w - 2 * w @ (te @ self.cross)
            return total
        return min(scales, key=loss)

    def held_out_weights(self) -> tuple[np.ndarray, np.ndarray]:
        """Per fold of blocks: weights fitted without it. Returns (FOLDS, A) and fold per row."""
        part = np.arange(self.blocks) % FOLDS
        w = []
        for k in range(FOLDS):
            inside = part != k
            w.append(self.solve(inside.astype(float), self.tuned(inside)))
        return np.array(w), part[self.block]

    def draws(self, scale: float, n: int = DRAWS, seed: int = 1) -> np.ndarray:
        rng = np.random.default_rng(seed)
        return np.array([
            self.solve(np.bincount(rng.integers(0, self.blocks, self.blocks), minlength=self.blocks).astype(float), scale)
            for _ in range(n)])


def binary_choice(taken, p, y, y_hat, match, ctx, names, *, split=None, seed: int = 0) -> dict:
    """A yes/no choice: its average effect, whether the situation changes it,
    and what following the better-rated option would have been worth.

    split: (values, edges) also reports the effect in each band of `values`.
    """
    ok = (p >= SUPPORT) & (p <= 1 - SUPPORT)
    t, p, y, y_hat, g = (np.asarray(a, np.float64)[ok] for a in (taken, p, y, y_hat, match))
    g = g.astype(int)
    phi = np.column_stack([np.ones(len(t), np.float32), ctx[ok]])
    ry, rt = y - y_hat, t - p
    average = (ry * rt).sum() / (rt ** 2).sum()
    _, idx = np.unique(g, return_inverse=True)
    se = np.sqrt((np.bincount(idx, (ry - average * rt) * rt) ** 2).sum()) / (rt ** 2).sum()

    fit = Effects(ry, phi * rt[:, None].astype(np.float32), g,
                  penalty=np.r_[1.0, np.full(ctx.shape[1], 3.0)], seed=seed)
    w, part = fit.held_out_weights()
    effect = np.einsum("ij,ij->i", phi, w[part].astype(np.float32))
    base = (ry ** 2).mean()

    # Doubly robust value of each option, then of always taking the better-rated one.
    yes = y_hat + (1 - p) * effect
    no = y_hat - p * effect
    yes = yes + t / p * (y - yes)
    no = no + (1 - t) / (1 - p) * (y - no)
    advised = effect > 0
    order = np.clip(np.searchsorted(np.quantile(effect, np.linspace(0, 1, 11)), effect, side="right") - 1, 0, 9)
    draws = fit.draws(1.0, 100, seed + 1)
    some = np.random.default_rng(seed).permutation(len(phi))[:200_000]
    each = phi[some] @ draws.T.astype(np.float32)
    low, high = np.quantile(each, 0.1, axis=1), np.quantile(each, 0.9, axis=1)
    gap_low = np.where(t[some] > 0, -high, low)       # surely better to have done the other thing
    full = fit.solve(np.ones(fit.blocks))
    bands = []
    if split is not None:
        edges = [-np.inf, *split[1], np.inf]
        for lo, hi in zip(edges, edges[1:]):
            q = (split[0][ok] >= lo) & (split[0][ok] < hi)
            if q.sum() > 1000:
                r = summary((yes - no)[q], g[q])
                bands.append({"from": None if lo == -np.inf else lo, "decisions": int(q.sum()),
                              "effect": r["mean"], "se": r["se"]})
    return {
        "bands": bands, "advises_it": float(advised.mean()),
        "decisions": int(ok.sum()), "games": int(len(np.unique(g))), "supported": float(ok.mean()),
        "average_effect": {"mean": float(average), "se": float(se)},
        "held_out_r2_gain": summary((ry ** 2 - (ry - effect * rt) ** 2) / base, g),
        "follow_advice_gain": summary(np.where(advised, yes, no) - y, g),
        "beats_one_rule_for_all": summary(
            np.where(advised, yes, no) - (yes if average > 0 else no), g),
        "advice_differs_from_player": float((advised != (t > 0)).mean()),
        "rated_vs_measured_by_decile": [
            [float(effect[order == k].mean()), float((yes - no)[order == k].mean()),
             summary((yes - no)[order == k], g[order == k])["se"]] for k in range(10)],
        "effect_quantiles": [float(q) for q in np.quantile(effect, [0.01, 0.1, 0.5, 0.9, 0.99])],
        "typical_80_half_width": float(np.median(high - low) / 2),
        "clear_share": float((gap_low >= MIN_GAP).mean()),
        "any_gap_share": float((gap_low > 0).mean()),
        "largest_weights": sorted(
            ([n, float(a), float(b)] for n, a, b in zip(["average", *names], full, draws.std(0))),
            key=lambda r: -abs(r[1]))[:12],
    }
