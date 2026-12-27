"""The win-probability currency and the item-job effect model. numpy only.

1. ValueModel: P(team wins | board), logistic, antisymmetric between sides.
2. JobModel: how much each job moves the board some minutes later,
   compared with other jobs in the same situation. Partially linear model:
   both the outcome and the choice are first regressed on the situation
   (cross-fitted by game), and only what is left over is compared. That removes
   "players who are ahead buy damage" as far as the recorded state explains it.
   It cannot remove reasons the timeline doesn't record.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .extract import CONTEXT, HORIZON_MIN, ROLES, STATE_FEATURES, Game
from .jobs import JOBS

LOGIT_CAP = 3.0        # about 95%; also the value of a game that ended
FOLDS = 5
DRAWS = 200
MAX_BLOCKS = 400
PENALTIES = [10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0]
J, C, R = len(JOBS), len(CONTEXT), len(ROLES)


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def fold_of(match_ids, k: int = FOLDS) -> np.ndarray:
    """Stable fold per game, independent of input order."""
    import zlib
    return np.array([zlib.crc32(m.encode()) % k for m in match_ids])


# --- value model -----------------------------------------------------------

def _value_design(states: np.ndarray, minutes: np.ndarray) -> np.ndarray:
    late = (minutes[:, None] - 20) / 10
    side = np.ones((len(states), 1))  # blue side is slightly favoured
    return np.hstack([states, states * late, side])


class ValueModel:
    def __init__(self, weights: np.ndarray):
        self.weights = weights

    @classmethod
    def fit(cls, states, minutes, blue_won, game_weight, ridge: float = 1.0) -> "ValueModel":
        x = _value_design(states, minutes)
        w = np.zeros(x.shape[1])
        for _ in range(50):
            p = sigmoid(x @ w)
            grad = x.T @ (game_weight * (p - blue_won)) + ridge * w
            hess = (x * (game_weight * p * (1 - p))[:, None]).T @ x + ridge * np.eye(len(w))
            step = np.linalg.solve(hess, grad)
            w -= step
            if np.abs(step).max() < 1e-8:
                break
        return cls(w)

    def logit(self, states, minutes) -> np.ndarray:
        """Blue side's log-odds of winning."""
        z = _value_design(np.atleast_2d(states), np.atleast_1d(minutes)) @ self.weights
        return np.clip(z, -LOGIT_CAP, LOGIT_CAP)


def fit_values(games: list[Game]) -> tuple[ValueModel, list[np.ndarray]]:
    """The final value model, plus out-of-fold logits for every game's frames."""
    folds = fold_of([g.match_id for g in games])

    def fit(rows):
        return ValueModel.fit(
            np.vstack([g.states for g in rows]),
            np.concatenate([g.minutes for g in rows]),
            np.concatenate([np.full(len(g.minutes), float(g.blue_won)) for g in rows]),
            # Minutes of one game are one observation, not thirty.
            np.concatenate([np.full(len(g.minutes), 1 / len(g.minutes)) for g in rows]),
        )

    by_fold = {k: fit([g for g, f in zip(games, folds) if f != k]) for k in set(folds)}
    held_out = [by_fold[f].logit(g.states, g.minutes) for g, f in zip(games, folds)]
    return fit(games), held_out


# --- decisions as arrays ---------------------------------------------------

def outcome_logit(logits: np.ndarray, frame: int, sign: int, won: bool, horizon: int) -> float:
    after = frame + horizon
    if after < len(logits):
        return float(sign * logits[after])
    return LOGIT_CAP if won else -LOGIT_CAP


def table(games: list[Game], logits: list[np.ndarray], at: str = "purchase") -> dict[str, np.ndarray]:
    """One row per decision, described at `at` (see extract.py)."""
    rows: dict[str, list] = {k: [] for k in (
        "match", "player", "champion", "item", "job", "slot", "role", "before", "after",
        "lane_gold", "own_gold", "level", "context")}
    for g, v in zip(games, logits):
        for d in g.decisions:
            m = d[at]
            before = float(d["sign"] * v[m["frame"]])
            ctx = list(m["context"])
            ctx[CONTEXT.index("ahead")] = before
            rows["match"].append(g.match_id)
            rows["before"].append(before)
            rows["after"].append(outcome_logit(
                v, m["frame"], d["sign"], (d["sign"] > 0) == g.blue_won, HORIZON_MIN[at]))
            rows["context"].append(ctx)
            for k in ("player", "champion", "item", "job", "slot", "role"):
                rows[k].append(d[k])
            for k in ("lane_gold", "own_gold", "level"):
                rows[k].append(m[k])
    return {k: np.array(v) for k, v in rows.items()}


def _onehot(idx, n):
    return np.eye(n)[np.asarray(idx, dtype=int)]


def situation(t: dict, ctx_z: np.ndarray, champions: dict[str, int]) -> np.ndarray:
    """Everything recorded about the moment, except the choice."""
    champ = np.zeros((len(t["job"]), len(champions) + 1))
    champ[np.arange(len(champ)), [champions.get(c, len(champions)) for c in t["champion"]]] = 1
    slot, role = _onehot(t["slot"], 5), _onehot(t["role"], R)
    b, minute = t["before"], ctx_z[:, CONTEXT.index("minute")]
    dense = np.column_stack([
        ctx_z, ctx_z ** 2, b * minute, t["lane_gold"], t["own_gold"] / 5, t["level"] / 5,
        slot, role, slot * minute[:, None], role * minute[:, None], role * b[:, None],
    ])
    return np.hstack([dense, champ])


def action(job, role, ctx_z: np.ndarray) -> np.ndarray:
    """job, job x context, job x role."""
    a = _onehot(job, J)
    return np.hstack([
        a,
        (a[:, :, None] * ctx_z[:, None, :]).reshape(len(a), -1),
        (a[:, :, None] * _onehot(role, R)[:, None, :]).reshape(len(a), -1),
    ])


def residualise(x, y, folds, penalty: float = 20.0):
    """y minus its cross-fitted prediction from x."""
    out = np.empty(y.shape)
    grams = {}
    for k in np.unique(folds):
        a = x[folds == k]
        grams[k] = (a.T @ a, a.T @ y[folds == k])
    xx, xy = (sum(g[i] for g in grams.values()) for i in (0, 1))
    for k, (gx, gy) in grams.items():
        w = np.linalg.solve(xx - gx + penalty * np.eye(len(xx)), xy - gy)
        out[folds == k] = y[folds == k] - x[folds == k] @ w
    return out


# --- choices comparable players make ---------------------------------------

class Habits:
    """How often this champion's players pick each job, shrunk to the role."""

    def __init__(self, role_counts: np.ndarray, champ_counts: dict[str, np.ndarray],
                 items: dict[str, dict[str, list[int]]]):
        self.role_counts = role_counts      # (role, slot, job)
        self.champ_counts = champ_counts    # "champion|role" -> (slot, job)
        self.items = items                  # "champion|role" -> job -> usual items

    @classmethod
    def fit(cls, t: dict) -> "Habits":
        role_counts = np.zeros((R, 5, J))
        np.add.at(role_counts, (t["role"], t["slot"], t["job"]), 1)
        champ_counts: dict[str, np.ndarray] = {}
        item_counts: dict[str, dict[int, dict[int, int]]] = {}
        for c, r, s, j, it in zip(t["champion"], t["role"], t["slot"], t["job"], t["item"]):
            key = f"{c}|{ROLES[r]}"
            champ_counts.setdefault(key, np.zeros((5, J)))[s, j] += 1
            row = item_counts.setdefault(key, {}).setdefault(int(j), {})
            row[int(it)] = row.get(int(it), 0) + 1
        items = {
            k: {JOBS[j]: sorted(n, key=n.get, reverse=True)[:3] for j, n in v.items()}
            for k, v in item_counts.items()
        }
        return cls(role_counts, champ_counts, items)

    def share(self, champion: str, role: int, slot: int, prior: float = 10.0) -> np.ndarray:
        base = self.role_counts[role, slot] + 0.5
        champ = self.champ_counts.get(f"{champion}|{ROLES[role]}", np.zeros((5, J)))
        # Nearby slots are informative; the same slot counts double.
        own = champ.sum(0) + champ[slot]
        return (own + prior * base / base.sum()) / (own.sum() + prior)

    def comparable(self, role: int, slot: int) -> np.ndarray:
        """Training decisions by the same role in the same item slot, per job."""
        return self.role_counts[role, slot]


# --- job effects -----------------------------------------------------------

class JobModel:
    def __init__(self, ctx_mean, ctx_sd, draws, theta, penalty):
        self.ctx_mean, self.ctx_sd = ctx_mean, ctx_sd
        self.theta = theta      # (A,)
        self.draws = draws      # (DRAWS, A), games resampled
        self.penalty = penalty

    @classmethod
    def fit(cls, t: dict, seed: int = 0, penalty: float | None = None,
            draws: int = DRAWS) -> "JobModel":
        mean, sd = t["context"].mean(0), t["context"].std(0) + 1e-9
        z = np.clip((t["context"] - mean) / sd, -3, 3)
        champions = {c: i for i, c in enumerate(sorted(set(t["champion"])))}
        x = situation(t, z, champions)
        folds = fold_of(t["match"])
        a = action(t["job"], t["role"], z)
        both = residualise(x, np.column_stack([t["after"], a]), folds)
        ry, ra = both[:, 0], both[:, 1:]

        # Decisions in one game share its outcome, so games are the unit that
        # is resampled and held out.
        _, game = np.unique(t["match"], return_inverse=True)
        block = np.random.default_rng(seed).permutation(game.max() + 1)[game] % MAX_BLOCKS
        n = block.max() + 1
        gram = np.zeros((n, ra.shape[1], ra.shape[1]))
        cross = np.zeros((n, ra.shape[1]))
        for b in range(n):
            m = block == b
            gram[b], cross[b] = ra[m].T @ ra[m], ra[m].T @ ry[m]

        # Interactions are penalised harder than the average effect of a job.
        scale = np.concatenate([np.ones(J), np.full(J * C + J * R, 3.0)])

        def solve(weights, lam):
            g = np.tensordot(weights, gram, 1)
            return np.linalg.solve(g + lam * np.diag(scale), weights @ cross)

        if penalty is None:
            part = np.arange(n) % FOLDS
            def loss(lam):
                total = 0.0
                for k in range(FOLDS):
                    th, out = solve((part != k).astype(float), lam), (part == k).astype(float)
                    total += th @ np.tensordot(out, gram, 1) @ th - 2 * th @ (out @ cross)
                return total
            penalty = min(PENALTIES, key=loss)
        rng = np.random.default_rng(seed + 1)
        boots = np.array([
            solve(np.bincount(rng.integers(0, n, n), minlength=n).astype(float), penalty)
            for _ in range(draws)
        ]).reshape(draws, -1)
        return cls(mean, sd, boots, solve(np.ones(n), penalty), penalty)

    def z(self, context) -> np.ndarray:
        return np.clip((np.atleast_2d(context) - self.ctx_mean) / self.ctx_sd, -3, 3)

    def effects(self, role: int, context) -> tuple[np.ndarray, np.ndarray]:
        """Log-odds effect of every job here: (J,) and (DRAWS, J)."""
        a = action(np.arange(J), np.full(J, role), np.repeat(self.z(context), J, 0))
        return a @ self.theta, self.draws @ a.T


# --- rating one decision ---------------------------------------------------

MIN_SHARE = 0.05       # comparable players really do pick it
MIN_COMPARABLE = 200   # and often enough to measure
MIN_GAP = 0.25         # log-odds, about 6 points of win chance in an even game
MIN_MARGIN = 0.15      # one choice clearly ahead of the runner-up


def rate(model: JobModel, habits: Habits, *, champion: str, role: int, slot: int,
         context, job: int) -> dict:
    """Compare the job that was picked with the others that were on the table.

    verdict: "clear"  a different job did clearly better
             "close"  the evidence doesn't separate the choices
             "thin"   too few comparable games to say anything
    """
    share = habits.share(champion, role, slot)
    n = habits.comparable(role, slot)
    mean, draws = model.effects(role, context)
    ok = (share >= MIN_SHARE) & (n >= MIN_COMPARABLE)
    shown = [j for j in range(J) if ok[j] or j == job]
    options = [{
        "job": JOBS[j], "share": float(share[j]), "comparable": int(n[j]),
        "supported": bool(ok[j]),
        "effect": float(mean[j] - mean[job]),
        "low": float(np.quantile(draws[:, j] - draws[:, job], 0.1)),
        "high": float(np.quantile(draws[:, j] - draws[:, job], 0.9)),
    } for j in shown]
    ranked = sorted((o for o in options if o["supported"]), key=lambda o: -o["effect"])
    if not ok[job] or len(ranked) < 2:
        return {"verdict": "thin", "best": None, "options": options}
    best, second = ranked[0], ranked[1]
    clear = (best["job"] != JOBS[job] and best["low"] >= MIN_GAP
             and best["effect"] - second["effect"] >= MIN_MARGIN)
    return {"verdict": "clear" if clear else "close",
            "best": best["job"] if clear else None, "options": options}


# --- saving ----------------------------------------------------------------

def save(path: str | Path, value: ValueModel, model: JobModel, habits: Habits, meta: dict) -> None:
    np.savez_compressed(
        path, value=value.weights, ctx_mean=model.ctx_mean, ctx_sd=model.ctx_sd,
        theta=model.theta, draws=model.draws, role_counts=habits.role_counts,
        extra=np.array(json.dumps({
            "meta": meta, "penalty": model.penalty, "items": habits.items,
            "champ_counts": {k: v.tolist() for k, v in habits.champ_counts.items()},
            "layout": [STATE_FEATURES, CONTEXT, JOBS, ROLES],
        })),
    )


def load(path: str | Path) -> tuple[ValueModel, JobModel, Habits, dict]:
    z = np.load(path, allow_pickle=False)
    extra = json.loads(str(z["extra"]))
    if extra["layout"] != [STATE_FEATURES, CONTEXT, JOBS, ROLES]:
        raise ValueError(f"{path} was trained with a different feature layout; retrain it")
    habits = Habits(z["role_counts"],
                    {k: np.array(v) for k, v in extra["champ_counts"].items()}, extra["items"])
    return (ValueModel(z["value"]),
            JobModel(z["ctx_mean"], z["ctx_sd"], z["draws"], z["theta"], extra["penalty"]),
            habits, extra["meta"])
