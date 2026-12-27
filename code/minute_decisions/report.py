"""Run both tests on one table of minutes and return totals only."""
from __future__ import annotations

import numpy as np

from . import effects as E
from . import families as F
from .audit import recall_audit, zone_audit
from .rift import ZONES
from .table import ROLES, Minutes

NZ = len(ZONES)
TRAIN_ROWS = 700_000     # enough for the situation models; whole games are kept


def value_report(t: Minutes, v: np.ndarray) -> dict:
    p, won, m = E.sigmoid(v), t["won"], t["minute"]
    out = {"overall": E.calibration(p, won)}
    for lo in range(0, 35, 5):
        q = (m >= lo) & (m < lo + 5)
        if q.sum() > 200:
            out[f"{lo}-{lo + 5} min"] = E.calibration(p[q], won[q])
    return out


def recall_report(t: Minutes, v: np.ndarray, *, drop: tuple[str, ...] = ()) -> dict:
    """Recall within the next minute, or stay. `drop` leaves columns out of the situation."""
    s = {k: a for k, a in F.situation(t, v).items() if k not in drop}
    rows = F.decision_rows(t)
    nxt = t.ahead(1)[rows]
    took, died = t["recall"][nxt], t["died"][nxt] & ~t["recall"][nxt]
    match, fold = t["match"][rows], E.folds_of(t["match"])[rows]
    later, won = F.after(t, v, F.RECALL_HORIZON)[rows] - v[rows], t["won"][rows].astype(np.float32)
    x = F.matrix(s, rows)
    fit = lambda y, binary: E.held_out(x, y, fold, binary=binary, categorical=F.CATEGORICAL,
                                       use=E.some_games(match, TRAIN_ROWS))
    p_took, p_died, y_hat, won_hat = fit(took, True), fit(died, True), fit(later, False), fit(won > 0, True)
    plan, p_plan = E.planned(took, died, p_took, p_died)
    ctx, names = F.contexts(t, s, rows)
    coin = (np.random.default_rng(1).random(len(rows)) < p_plan).astype(np.float32)
    # Spending gold is the main reason to recall, so a real effect should not
    # be largest when there is nothing to spend.
    purse = (s["unspent"][rows], [300, 600, 900, 1300, 1800])
    test = lambda choice, p, y, hat: E.binary_choice(choice, p, y, hat, match, ctx, names, split=purse)
    return {
        "taken_share": float(took.mean()), "died_first_share": float(died.mean()),
        "board_3_min_later": test(plan, p_plan, later, y_hat),
        "won_the_game": test(plan, p_plan, won, won_hat),
        # What the rating spec's label would have shown, with every death counted as "stayed".
        "uncorrected_average": test(took.astype(np.float32), p_took, later, y_hat)["average_effect"],
        "placebo": test(coin, p_plan, later, y_hat),
    }


def _onehot(i, n):
    out = np.zeros((len(i), n), np.float32)
    out[np.arange(len(i)), i.astype(int)] = 1
    return out


def zone_report(t: Minutes, v: np.ndarray, max_rows: int = 1_000_000) -> dict:
    """Where the player is at a minute mark, scored three ways.

    as specified:  from the mark before to the mark after, as section 4.3 says
    already past:  only the minute that ended when the position was recorded
    looking ahead: from the position onward, with that moment's board known
    A real effect of being somewhere has to show up in the last one.
    """
    s, all_rows = F.situation(t, v), F.decision_rows(t)
    all_rows = all_rows[(all_rows > t.start[all_rows])]
    rows = all_rows[E.some_games(t["match"][all_rows], max_rows)]
    match, fold = t["match"][rows], E.folds_of(t["match"])[rows]
    role, z = t["role"][rows], t["zone"][rows]
    drop = {"role", "champion", "zone", "zone_before", "x", "y", "from_home", "moved"}

    def leftover(known_at, columns):
        """Residuals after a linear model of the board at `known_at`."""
        n = np.column_stack([s[c][known_at].astype(np.float32) for c in F.SITUATION if c not in drop])
        n = np.clip((n - n.mean(0)) / (n.std(0) + 1e-6), -4, 4)
        stage = np.clip((t["minute"][known_at] - F.FIRST) // 3, 0, 8)
        champion = s["champion"][known_at].astype(int)
        before = t["zone"][known_at] if known_at is not rows else t["zone"][t.back(1)[rows]]
        x = np.hstack([np.ones((len(rows), 1), np.float32), n, n * n, _onehot(role * 9 + stage, 45),
                       _onehot(role * NZ + before, 5 * NZ), _onehot(champion, champion.max() + 1)])
        return E.linear_leftover(x, columns, fold)

    where = np.hstack([_onehot(z, NZ), _onehot(role * NZ + z, 5 * NZ)])
    past = t.back(1)[rows]
    y_past = np.column_stack([F.after(t, v, 1)[rows] - v[past], v[rows] - v[past]])
    y_next = np.column_stack([F.after(t, v, F.ZONE_HORIZON)[rows] - v[rows], t["won"][rows]])
    a, b = (leftover(k, np.hstack([y, where]).astype(np.float32)) for k, y in ((past, y_past), (rows, y_next)))
    penalty = np.r_[np.ones(NZ), np.full(5 * NZ, 3.0)]
    share = np.bincount(z, minlength=NZ) / len(z)
    out = {"decisions": len(rows)}
    for name, res, col in (("as specified", a, 0), ("already past", a, 1),
                           ("looking ahead", b, 0), ("looking ahead, won the game", b, 1)):
        ry, ra = res[:, col], res[:, 2:]
        fit = E.Effects(ry, ra, match, penalty=penalty, blocks=200)
        w, part = fit.held_out_weights()
        guess = np.empty(len(ry), np.float32)
        for k in range(E.FOLDS):
            guess[part == k] = ra[part == k] @ w[k].astype(np.float32)
        full, spread = fit.solve(np.ones(fit.blocks))[:NZ], fit.draws(1.0, 60)[:, :NZ].std(0)
        out[name] = {
            "held_out_r2_gain": E.summary((ry ** 2 - (ry - guess) ** 2) / (ry ** 2).mean(), match),
            "zones": sorted(([ZONES[j], float(full[j] - full @ share), float(spread[j]), float(share[j])]
                             for j in range(NZ)), key=lambda r: -r[1]),
        }
    return out


def run(t: Minutes) -> dict:
    v = F.value(t)
    has_body = "health" in t.c
    out = {
        "games": int(len(np.unique(t["match"]))), "player_games": int(len(np.unique(t["player_game"]))),
        "value": value_report(t, v), "recall_audit": recall_audit(t), "zone_audit": zone_audit(t),
        "recall": recall_report(t, v),
    }
    if has_body:
        # Does recalling still look good once health, mana and nearby players are known?
        out["recall_without_health_or_neighbours"] = recall_report(t, v, drop=tuple(F.OPTIONAL))
    out["zone"] = zone_report(t, v)
    return out
