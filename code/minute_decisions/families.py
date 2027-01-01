"""Turn minute rows into the two decisions under test, with their situations."""
from __future__ import annotations

import numpy as np

from .effects import FOLDS, LOGIT_CAP, folds_of
from .rift import FOUNTAIN, Z, ZONES
from .table import ROLES, Minutes, minutes_since

RECALL_HORIZON = 3       # minutes, from the rating spec
ZONE_HORIZON = 2
FIRST, LAST = 3, 28      # laning starts by 3:00; after 28:00 games thin out fast


def _diff(t: Minutes, name: str) -> np.ndarray:
    return t[f"team_{name}"] - t[f"enemy_{name}"]


def board(t: Minutes) -> np.ndarray:
    """What the win-probability model sees, from the player's own side."""
    recent = lambda name, k: _diff(t, name) - _diff(t, name)[t.back(k)]
    return np.column_stack([
        t["team_gold"] / 1000, t["team_gold"] / (100 * (t["minute"] + 5)),
        t["lane_xp"] / 1000, t["lane_gold"] / 1000,
        _diff(t, "kills") / 5, _diff(t, "towers"), recent("inhibitors", 5), _diff(t, "dragons"),
        (t["team_dragons"] >= 4) * 1.0 - (t["enemy_dragons"] >= 4), recent("barons", 3),
        _diff(t, "voidgrubs") / 3, _diff(t, "heralds"),
        # The player's own purse is left out on purpose. Shopping empties it, so
        # any weight on it would reward or punish the recall itself.
        np.where(t["blue"], 1.0, -1.0),
    ]).astype(np.float64)


def value(t: Minutes) -> np.ndarray:
    """Held-out log-odds that the player's team wins, for every row."""
    from item_jobs.model import ValueModel

    x, fold = board(t), folds_of(t["match"])
    weight = 1.0 / (t.end - t.start + 1)          # a game counts once, however long
    out = np.empty(len(t))
    for k in range(FOLDS):
        tr = fold != k
        m = ValueModel.fit(x[tr], t["minute"][tr].astype(float), t["won"][tr].astype(float), weight[tr])
        out[~tr] = m.logit(x[~tr], t["minute"][~tr].astype(float))
    return out


def after(t: Minutes, v: np.ndarray, k: int) -> np.ndarray:
    """Log-odds k minutes later; a finished game counts as its result."""
    over = t.row + k > t.end
    return np.where(over, np.where(t["won"], LOGIT_CAP, -LOGIT_CAP), v[t.ahead(k)])


SITUATION = [
    "role", "champion", "zone", "zone_before", "minute", "blue", "x", "y", "from_home", "moved",
    "ahead", "ahead_change_1", "ahead_change_3", "total_gold", "unspent", "level", "xp", "cs",
    "lane_gold", "lane_xp", "team_gold", "taken_1", "taken_2", "dealt_1", "dealt_2", "cs_1", "cs_2",
    "kills_2", "assists_2", "deaths_4", "since_visit", "since_death", "since_dragon", "since_baron",
    "team_dragons", "enemy_dragons", "team_towers", "enemy_towers", "team_kills_2", "enemy_kills_2",
    "kills", "deaths",
]
CATEGORICAL = [SITUATION.index(c) for c in ("role", "zone", "zone_before")]
OPTIONAL = ["health", "mana", "allies_near", "enemies_near", "allies_dead", "enemies_dead"]


def situation(t: Minutes, v: np.ndarray) -> dict[str, np.ndarray]:
    """Everything known at the minute mark, before the choice."""
    b1, b3 = t.back(1), t.back(3)
    dragons, barons = t["team_dragons"] + t["enemy_dragons"], t["team_barons"] + t["enemy_barons"]
    s = {
        "role": t["role"], "champion": t["champion"], "zone": t["zone"], "zone_before": t["zone"][b1],
        "minute": t["minute"], "blue": t["blue"], "x": t["x"], "y": t["y"],
        "from_home": np.hypot(t["x"] - FOUNTAIN[0], t["y"] - FOUNTAIN[1]),
        "moved": np.hypot(t["x"] - t["x"][b1], t["y"] - t["y"][b1]),
        "ahead": v, "ahead_change_1": v - v[b1], "ahead_change_3": v - v[b3],
        "unspent": t["gold"], "taken_1": t.gained("taken"), "taken_2": t.gained("taken", 2),
        "dealt_1": t.gained("dealt"), "dealt_2": t.gained("dealt", 2),
        "cs_1": t.gained("cs"), "cs_2": t.gained("cs", 2), "kills_2": t.gained("kills", 2),
        "assists_2": t.gained("assists", 2), "deaths_4": t.gained("deaths", 4),
        "since_visit": minutes_since(t, t["bought"] | t["at_base"]), "since_death": minutes_since(t, t["died"]),
        "since_dragon": minutes_since(t, dragons > dragons[b1]), "since_baron": minutes_since(t, barons > barons[b1]),
        "team_kills_2": t.gained("team_kills", 2), "enemy_kills_2": t.gained("enemy_kills", 2),
    }
    for name in (*SITUATION, *OPTIONAL):
        if name not in s and name in t.c:
            s[name] = t[name]
    return s


def matrix(s: dict, rows: np.ndarray) -> np.ndarray:
    names = [*SITUATION, *(n for n in OPTIONAL if n in s)]
    return np.column_stack([s[n][rows].astype(np.float32) for n in names])


def decision_rows(t: Minutes) -> np.ndarray:
    """Minute marks where the player is up, away from base, and the game goes on."""
    alive = ~t["died"] & (t["health"] > 0 if "health" in t.c else True)
    return np.flatnonzero(
        (t["minute"] >= FIRST) & (t["minute"] <= LAST) & (t.row < t.end) & alive & ~t["at_base"])


def contexts(t: Minutes, s: dict, rows: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """Plain-language things that could change whether a choice is good."""
    due = (s["since_dragon"] >= 4) & (t["minute"] >= 4)
    cols = {
        "minute": t["minute"], "ahead": s["ahead"], "unspent gold": np.sqrt(s["unspent"]),
        "unspent gold squared": s["unspent"] ** 2 / 1e6, "lane lead": s["lane_gold"],
        "damage taken": np.log1p(np.maximum(0, s["taken_2"])), "minutes since base": s["since_visit"],
        "distance from home": s["from_home"], "dragon due": due, "recent kill": s["kills_2"] > 0,
        "team just won a fight": s["team_kills_2"] - s["enemy_kills_2"],
        **{n: s[n] for n in OPTIONAL if n in s},
    }
    z = np.column_stack([c[rows].astype(np.float64) for c in cols.values()])
    z = np.clip((z - z.mean(0)) / (z.std(0) + 1e-9), -3, 3)
    place = s["zone"][rows]
    extra = {
        "in own half": np.isin(place, [Z[n] for n in ZONES if "own" in n]),
        "in enemy half": np.isin(place, [Z[n] for n in ZONES if "enemy" in n]),
        **{r.lower(): s["role"][rows] == i for i, r in enumerate(ROLES)},
    }
    z = np.column_stack([z, *[e - e.mean() for e in extra.values()]])
    return z.astype(np.float32), [*cols, *extra]
