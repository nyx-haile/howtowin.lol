"""What players of each rank do, and which habits are worth talking about.

Three questions, answered from the public all-ranks set:

1. What is normal for this role, rank and champion?
2. Does a habit repeat from game to game? If a player's odd games don't
   resemble their even games, it is luck and stays out of the report.
3. Which habits separate one rank from the next, with the others held equal?
   Win rate can't answer this: matchmaking holds everyone near 50%.

The result is one small JSON file. A report needs only that file and the
player's own games, so it costs next to nothing to serve.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from item_jobs.model import ValueModel

from .habits import ALL, HABITS
from .words import HABIT

TIERS = ["IRON", "BRONZE", "SILVER", "GOLD", "PLATINUM", "EMERALD", "DIAMOND",
         "MASTER", "GRANDMASTER", "CHALLENGER"]
MIN_GAMES = 8          # in one role, for a player to count when measuring repeatability
MIN_RELIABILITY = 0.5  # over 20 games
CHAMPION_PRIOR = 40    # games of the role average mixed into each champion's own
# Death timers, gold and wards all grow late in a game, so each habit gets an
# offset at these game lengths (minutes), joined by straight lines.
LENGTHS = [17.5, 20, 22.5, 25, 27.5, 30, 32.5, 35, 37.5, 40, 45]
NEIGHBOURS = 12        # champions kept per champion for "players also play"


def load(folder: str | Path) -> pd.DataFrame:
    files = sorted(Path(folder).glob("*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df[df.tier.isin(TIERS)].drop_duplicates(["match", "player"])
    return df.assign(rank=df.tier.map(TIERS.index))


def length_offset(table: dict, minutes: pd.Series) -> np.ndarray:
    """How far a habit normally moves in a game this long."""
    return np.interp(minutes, LENGTHS, table.get("length", [0.0] * len(LENGTHS)))


def measure(df: pd.DataFrame, habit) -> pd.Series:
    """The habit's value per game; NaN where it can't be measured."""
    v = habit.value(df).astype(float)
    return v if habit.where is None else v.where(habit.where(df))


def shrink(left: pd.DataFrame, start: pd.Series) -> pd.Series:
    """Averages pulled toward `start`, more so where there are few games."""
    left = left.reindex(start.index, fill_value=0)
    return (left["sum"] + CHAMPION_PRIOR * start) / (left["size"] + CHAMPION_PRIOR)


def _fit_role(d: pd.DataFrame, habit, start: dict | None = None) -> tuple[dict, pd.Series]:
    """Averages for one role, and each game's distance from what is normal.

    `start` holds offsets from an older fit, used where these games are few.
    """
    start = start or {}
    v = measure(d, habit)
    ok = v.notna()
    d, v = d[ok], v[ok]
    names = sorted(set(d.champion) | set(start.get("champion", {})))
    champion0 = pd.Series(start.get("champion", {}), dtype=float).reindex(names, fill_value=0.0)
    length0 = pd.Series(start.get("length", [0.0] * len(LENGTHS)))
    offset = champion0
    mark = np.abs(d.minutes.to_numpy()[:, None] - np.array(LENGTHS)).argmin(1)
    length = length0
    longer = np.interp(d.minutes, LENGTHS, length)
    for _ in range(4):   # rank averages, champion offsets and length offsets, alternated
        tier = (v - d.champion.map(offset) - longer).groupby(d["rank"]).mean()
        left = (v - d["rank"].map(tier) - longer).groupby(d.champion).agg(["sum", "size"])
        offset = shrink(left, champion0)
        left = (v - d["rank"].map(tier) - d.champion.map(offset)).groupby(mark).agg(["sum", "size"])
        length = shrink(left, length0)
        longer = np.interp(d.minutes, LENGTHS, length)
    gap = v - d["rank"].map(tier) - d.champion.map(offset) - longer
    return {"tier": {TIERS[i]: round(float(x), 4) for i, x in tier.items()},
            "champion": {c: round(float(x), 4) for c, x in offset.items()},
            "length": [round(float(x), 4) for x in length]}, gap


def _spread(d: pd.DataFrame, gap: pd.Series) -> dict | None:
    """Split game-to-game noise from lasting differences between players."""
    g = pd.DataFrame({"p": d.loc[gap.index, "player"], "v": gap})
    by = g.groupby("p").v
    n = by.size()
    keep = n[n >= MIN_GAMES].index
    if len(keep) < 50:
        return None
    n, mean, var = n[keep], by.mean()[keep], by.var()[keep]
    noise = float(np.average(var, weights=n - 1))
    lasting = max(1e-9, float(mean.var() - (noise / n).mean()))
    return {"noise": round(noise ** 0.5, 4), "player_sd": round(lasting ** 0.5, 4),
            "reliability20": round(lasting / (lasting + noise / 20), 3), "players": len(keep)}


def fit(df: pd.DataFrame) -> dict:
    ref: dict = {"tiers": TIERS, "games": int(df.match.nunique()),
                 "patches": sorted(df.patch.unique().tolist()), "habits": {}, "ladder": {},
                 "curves": {}, "also_play": {}}
    gaps: dict[str, dict[str, pd.Series]] = {r: {} for r in ALL}
    for role in ALL:
        d = df[df.role == role]
        for h in HABITS:
            if role not in h.roles:
                continue
            table, gap = _fit_role(d, h)
            spread = _spread(d, gap)
            if spread is None:
                continue
            ref["habits"].setdefault(h.key, {})[role] = table | spread
            gaps[role][h.key] = gap + d.loc[gap.index, "rank"].map(
                {i: table["tier"][t] for i, t in enumerate(TIERS) if t in table["tier"]})
        ref["ladder"][role] = _ladder(d, gaps[role], ref["habits"], role)
        ref["curves"][role] = {TIERS[i]: _curve(g.cs_curve) for i, g in d.groupby("rank")}
        ref["also_play"][role] = also_play(pool_table(d))
    return ref


def refresh(ref: dict, df: pd.DataFrame) -> dict:
    """Add a newer season's averages beside the ones already there.

    What is normal shifts with each season and needs few games to measure. Which
    habits repeat and which separate ranks shifts slowly and needs thousands of
    players, so those stay as fitted on the large set. Champion and length
    offsets start from the large set too, and move as far as the games support.
    """
    ref = json.loads(json.dumps(ref))
    seasons = df.patch.str.split(".").str[0]
    season = seasons.mode()[0]
    df = df[seasons == season]
    new: dict = {"games": int(df.match.nunique()), "patches": patch_order(df.patch), "habits": {}, "curves": {}}
    for role in ALL:
        d = df[df.role == role]
        for h in HABITS:
            old = ref["habits"].get(h.key, {}).get(role)
            if old is not None:
                new["habits"].setdefault(h.key, {})[role] = _fit_role(d, h, old)[0]
        new["curves"][role] = {TIERS[i]: _curve(g.cs_curve) for i, g in d.groupby("rank")}
    ref.setdefault("seasons", {})[season] = new
    return ref


def patch_order(patches) -> list[str]:
    return sorted(set(patches), key=lambda p: [int(x) for x in p.split(".")])


def normal(ref: dict, key: str, role: str, tier: str, d: pd.DataFrame) -> pd.Series:
    """What this rank does in each of these games: same season, champion and length."""
    base = ref["habits"][key][role]
    out = pd.Series(np.nan, index=d.index)
    for season, g in d.groupby(d.patch.str.split(".").str[0]):
        t = ref.get("seasons", {}).get(season, {}).get("habits", {}).get(key, {}).get(role, base)
        t = t if tier in t["tier"] else base
        out[g.index] = t["tier"][tier] + g.champion.map(t["champion"]).fillna(0.0) + length_offset(t, g.minutes)
    return out


def _curve(curves: pd.Series) -> list[float]:
    """Average CS at each minute, among games that lasted that long."""
    longest = max(map(len, curves))
    m = np.full((len(curves), longest), np.nan)
    for i, c in enumerate(curves):
        m[i, :len(c)] = c
    enough = (~np.isnan(m)).sum(0) >= 100
    return [round(float(x), 1) for x in np.nanmean(m[:, enough], 0)]


def fit_value(folder: str | Path) -> list[float]:
    """Win probability from the board, on every rank. Same model as item_jobs."""
    s = pd.concat([pd.read_parquet(f) for f in sorted(Path(folder).glob("*.states"))], ignore_index=True)
    weight = 1 / s.groupby("match").match.transform("size")
    v = ValueModel.fit(np.vstack(s.s), s.minute.to_numpy(), s.blue_won.to_numpy(float), weight.to_numpy())
    return v.weights.tolist()


def pool_table(d: pd.DataFrame) -> pd.DataFrame:
    """Games per player per champion in one role, for players with enough games."""
    c = d.groupby(["player", "champion"]).size().unstack(fill_value=0)
    return c[c.sum(axis=1) >= MIN_GAMES]


def also_play(pools: pd.DataFrame) -> dict[str, dict[str, list[float]]]:
    """For players of each champion: which others they play, against everyone.

    Each entry is [share of this champion's players, share of all players].
    """
    if len(pools) < 50:
        return {}
    x = (pools.to_numpy() > 0).astype(float)
    names, popular, both = list(pools.columns), x.sum(0), x.T @ x
    out = {}
    for i, a in enumerate(names):
        if popular[i] < 10:
            continue
        # 20 average players mixed in, so a champion with few players says little.
        share = (both[i] + 20 * popular / len(x)) / (popular[i] + 20)
        share[i] = 0
        lift = share / np.sqrt(popular / len(x) + 0.02)
        out[a] = {names[j]: [round(float(share[j]), 3), round(float(popular[j] / len(x)), 3)]
                  for j in np.argsort(-lift)[:NEIGHBOURS]}
    return out


def suggest(table: dict, pool: dict[str, int]) -> list[tuple[str, float]]:
    """Champions played by people with this pool, most distinctive first."""
    score: dict[str, float] = {}
    for mine, n in pool.items():
        for other, (share, everyone) in table.get(mine, {}).items():
            if other not in pool:
                score[other] = score.get(other, 0) + n ** 0.5 * share / (everyone + 0.02) ** 0.5
    return sorted(score.items(), key=lambda kv: -kv[1])


def check_suggestions(df: pd.DataFrame) -> dict:
    """Hide one champion from a player's pool. Do we name it in five tries?

    Players in the test fold never help build the table that is tested.
    """
    out = {}
    for role in ALL:
        pools = pool_table(df[df.role == role])
        fold = np.arange(len(pools)) % 5
        np.random.default_rng(0).shuffle(fold)
        ours, popular = [], []
        for k in range(5):
            train = pools[fold != k]
            table, common = also_play(train), (train > 0).sum().sort_values(ascending=False).index
            for _, row in pools[fold == k].iterrows():
                pool = row[row > 0].sort_values(ascending=False)
                if len(pool) < 3:
                    continue
                for hidden in pool.index[1:4]:
                    known = pool.drop(hidden).to_dict()
                    ours.append(hidden in [c for c, _ in suggest(table, known)[:5]])
                    popular.append(hidden in [c for c in common if c not in known][:5])
        out[role] = {"named": round(float(np.mean(ours)), 3), "most_popular_named": round(float(np.mean(popular)), 3),
                     "tries": len(ours)}
    return out


def _ladder(d: pd.DataFrame, values: dict[str, pd.Series], habits: dict, role: str) -> dict:
    """Ranks gained per one player-sized step of each habit, others held equal."""
    # Only habits a report can name. Deaths go in once, as time spent dead: the
    # other death counts overlap with it and would split its weight between them.
    keys = [k for k in values if k in HABIT and habits[k][role]["reliability20"] >= MIN_RELIABILITY]
    x = pd.DataFrame({k: values[k] for k in keys})
    n = d.groupby("player").size()
    g = x.join(d[["player", "rank"]]).groupby("player")
    m = g.mean()[n >= MIN_GAMES].dropna()
    if len(m) < 100:
        return {"weights": {}, "r2": None, "players": len(m)}
    y = m.pop("rank").to_numpy()
    scale = np.array([habits[k][role]["player_sd"] for k in keys])
    z = (m[keys].to_numpy() - m[keys].to_numpy().mean(0)) / scale
    fold = np.arange(len(z)) % 5
    np.random.default_rng(0).shuffle(fold)

    def solve(a, b):
        return np.linalg.solve(a.T @ a + 5 * np.eye(a.shape[1]), a.T @ (b - b.mean()))

    guess = np.empty(len(y))
    for k in range(5):
        tr = fold != k
        guess[~tr] = y[tr].mean() + z[~tr] @ solve(z[tr], y[tr])
    draws = np.array([solve(z[i], y[i]) for i in
                      (np.random.default_rng(s).integers(0, len(y), len(y)) for s in range(100))])
    return {"weights": {k: round(float(w), 3) for k, w in zip(keys, solve(z, y))},
            "se": {k: round(float(s), 3) for k, s in zip(keys, draws.std(0))},
            "r2": round(float(1 - ((y - guess) ** 2).sum() / ((y - y.mean()) ** 2).sum()), 3),
            "players": len(y)}


def save(ref: dict, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(ref))
