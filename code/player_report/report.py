"""One player's games -> the report the site shows.

The main finding is the habit with the most rank attached to it, not the
biggest gap: how far the player sits from people of their own rank on the same
champions, shrunk toward normal when there are few games, times how strongly
that habit separates ranks. See benchmark.py for where both come from.
"""
from __future__ import annotations

from collections import Counter
from math import erf, sqrt

import numpy as np
import pandas as pd

from item_jobs.model import ValueModel
from item_jobs.review import compact_replay

from . import moments
from .benchmark import MIN_RELIABILITY, measure, normal, patch_order, suggest
from .extract import rows
from .habits import BY_KEY
from .words import DEATHS, EARLY_DEATHS_CUE, HABIT, NOT_A_HABIT, PERCENT, ROLE, next_tier, show

# Findings are right about as often from 3 games as from 10; fewer games only
# mean fewer findings, because the certainty rule already asks for more proof.
MIN_REPORT_GAMES = 5
SURE = 0.9             # how sure before something is stated as a habit
NOTABLE = 0.4          # and at least this many player-to-player steps from normal
FAR, FAR_SURE = 1.0, 0.95   # the higher bar for a habit with no proven link to rank
MIN_CLIMB = 0.25       # player-sized steps between the lowest and highest rank
CLIMB_TIERS = ("IRON", "BRONZE", "SILVER", "GOLD", "PLATINUM", "EMERALD", "DIAMOND")
MIN_LIFT = 1.15        # a suggestion must be clearly more common among players like this
SPLIT_T = 2.5          # how far apart two halves must be to call them different


def compare(d: pd.DataFrame, key: str, tier: str, ref: dict) -> dict | None:
    """The player against their own rank, on the same champions in games as long."""
    role = d.role.iloc[0]
    table = ref["habits"].get(key, {}).get(role)
    if table is None or tier not in table["tier"]:
        return None
    v = measure(d, BY_KEY[key]).dropna()
    if len(v) < MIN_REPORT_GAMES:
        return None
    expected = normal(ref, key, role, tier, d.loc[v.index])
    gap = float((v - expected).mean())
    var, noise = table["player_sd"] ** 2, table["noise"] ** 2 / len(v)
    keep = var / (var + noise)
    steps = keep * gap / table["player_sd"]
    sd = sqrt(max(1e-9, 1 - keep))
    better = BY_KEY[key].better
    up = next_tier(tier, ref["tiers"])
    above = float(normal(ref, key, role, up, d.loc[v.index]).mean()) if up in table["tier"] else None
    return {
        "key": key, "values": v, "normal": expected,
        "you": float(v.mean()), "peers": float(expected.mean()),
        "above": above,
        "steps": steps * better,    # positive is the side higher ranks are on
        "sure": 0.5 * (1 + erf(abs(steps) / sd / sqrt(2))),
        "repeats": table["reliability20"],
    }


def matters(key: str, role: str, ref: dict) -> float:
    """Rank attached to one step of this habit, or 0 when that isn't established."""
    ladder = ref["ladder"][role]
    w = ladder["weights"].get(key, 0.0) * BY_KEY[key].better
    if w <= 2 * ladder.get("se", {}).get(key, 0.0) or climb(key, role, ref) < MIN_CLIMB:
        return 0.0
    return w


def climb(key: str, role: str, ref: dict) -> float:
    """Player-sized steps by which the plain averages improve, lowest rank to highest.

    Holding other habits equal can make one look useful that higher ranks don't
    do more of. Good junglers place fewer wards, because they carry a sweeper.
    """
    table = ref["habits"][key][role]
    tiers = [t for t in ref["tiers"] if t in table["tier"] and t in CLIMB_TIERS]
    if len(tiers) < 2:
        return 0.0
    slope = np.polyfit(range(len(tiers)), [table["tier"][t] for t in tiers], 1)[0]
    return float(slope * (len(tiers) - 1) * BY_KEY[key].better / table["player_sd"])


def split(c: dict, d: pd.DataFrame) -> dict | None:
    """A champion on which the player does this differently, if there is one."""
    gap = c["values"] - c["normal"]
    d = d.loc[gap.index]
    options = [(f"{{{name}}}", "your other champions", d.champion == name)
               for name, n in Counter(d.champion).items()]
    best, best_t = None, SPLIT_T
    for a, b, mask in options:
        x, y = gap[mask], gap[~mask]
        if min(len(x), len(y)) < 4:
            continue
        # Compared after removing what is normal for the champion, shown as played.
        t = abs(x.mean() - y.mean()) / max(1e-9, sqrt(x.var() / len(x) + y.var() / len(y)))
        if t > best_t:
            best_t = t
            raw = c["values"]
            best = {"a": a, "b": b, "a_value": show(c["key"], raw[mask].mean()), "a_games": len(x),
                    "b_value": show(c["key"], raw[~mask].mean()), "b_games": len(y)}
    return best


def death_shape(d: pd.DataFrame, tier: str, ref: dict) -> dict | None:
    """What the player's deaths have in common that other players' don't."""
    found = []
    for key, (title, unit) in DEATHS.items():
        c = compare(d, key, tier, ref)
        if c and c["repeats"] >= MIN_RELIABILITY and c["steps"] < -NOTABLE and c["sure"] >= SURE:
            found.append((c["steps"], {"key": key, "title": title, "unit": unit,
                                       "you": round(c["you"], 1), "peers": round(c["peers"], 1)}))
    return min(found, key=lambda x: x[0])[1] if found else None


def goal(c: dict) -> float:
    """Own rank's normal if below it, else the next rank's."""
    if c["steps"] < 0:
        return c["peers"]
    return c["above"] if c["above"] is not None else c["peers"]


def early_deaths(d: pd.DataFrame, tier: str, ref: dict) -> dict | None:
    """Low lane farm often follows from dying early, so the advice should too.

    Not for junglers: they have no lane to be pushed out of.
    """
    c = compare(d, "lane_deaths", tier, ref) if d.role.iloc[0] != "JUNGLE" else None
    if not c or c["repeats"] < MIN_RELIABILITY or c["steps"] > -NOTABLE or c["sure"] < SURE:
        return None
    return {"you": round(c["you"], 1), "peers": round(c["peers"], 1)}


def finding(c: dict, d: pd.DataFrame, tier: str, ref: dict, games: list, weak: bool) -> dict:
    key, w = c["key"], HABIT[c["key"]]
    shape = death_shape(d, tier, ref) if key == "time_dead" and weak else None
    scale = 100 if key in PERCENT else 1
    order = {i: n for n, i in enumerate(d.index)}
    # Out of the games it could be measured in, how many fell on the wrong side.
    side = (c["values"] - c["normal"]) * BY_KEY[key].better
    out = {
        "key": key, "title": w["weak"] if weak else w["strong"], "name": w["name"], "unit": w["unit"],
        "why": w["why"], "digits": w["digits"], "better": BY_KEY[key].better,
        "you": round(c["you"] * scale, 2), "peers": round(c["peers"] * scale, 2),
        "above": None if c["above"] is None else round(c["above"] * scale, 2),
        "games": [{"game": order[i], "value": round(float(v) * scale, 2),
                   "normal": round(float(c["normal"][i]) * scale, 2)} for i, v in c["values"].items()],
        "wrong_side": int((side < 0).sum()), "measured": len(side),
        "split": split(c, d), "shape": shape, "moments": [], "cue": None, "goal": None,
        "root": early_deaths(d, tier, ref) if weak and key == "farm_early" else None,
    }
    if weak:
        out["cue"] = EARLY_DEATHS_CUE if out["root"] else w["cue"]
        out["goal"] = show(key, goal(c))
        out["moments"] = moments.pick(games, key, shape["key"] if shape else None)
    return out


def cs_curve(d: pd.DataFrame, tier: str, ref: dict) -> dict:
    """CS by minute beside the player's rank, moved to the champions they play."""
    role = d.role.iloc[0]
    # Each season's curve counts as much as the games played in it.
    share = d.patch.str.split(".").str[0].value_counts(normalize=True)
    sets = [(w, ref.get("seasons", {}).get(s, {}).get("curves", {}).get(role, {})) for s, w in share.items()]
    base, table = ref["curves"][role], {}
    for t in (tier, next_tier(tier, ref["tiers"])):
        if t in base:
            lines = [(w, c.get(t) or base[t]) for w, c in sets]
            table[t] = [sum(w * x[m] for w, x in lines) for m in range(min(len(x) for _, x in lines))]
    n = min(25, min(len(table[tier]), int(np.median([len(c) for c in d.cs_curve]))))
    mine = [round(float(np.mean([c[m] for c in d.cs_curve if len(c) > m])), 1) for m in range(n)]
    early = ref["habits"].get("farm_early", {}).get(role)
    late = ref["habits"].get("farm_mid", {}).get(role)

    def shift(m: int) -> float:
        if not early:
            return 0.0
        a = d.champion.map(early["champion"]).fillna(0).mean() * min(m, 14) / 10
        b = d.champion.map(late["champion"]).fillna(0).mean() * max(0, m - 14) if late else 0
        return float(a + b)

    up = next_tier(tier, ref["tiers"])
    line = lambda t: [round(table[t][m] + shift(m + 1), 1) for m in range(min(n, len(table[t])))]
    return {"you": mine, "peers": line(tier), "above": line(up) if up in table else None}


def champions(d: pd.DataFrame, tier: str, ref: dict, found: list[dict]) -> dict:
    role = d.role.iloc[0]
    pool = [{"champion": c, "games": len(g), "wins": int(g.won.sum()), "gold14": round(float(g.gold14.mean()))}
            for c, g in d.groupby("champion")]
    pool.sort(key=lambda p: (-p["games"], p["champion"]))
    table = ref["also_play"][role]
    played = {p["champion"]: p["games"] for p in pool}
    ideas = []
    for name, _ in suggest(table, played):
        links = sorted(((table[m][name], m) for m in played if name in table.get(m, {})),
                       key=lambda x: -x[0][0] * played[x[1]] ** 0.5)
        (share, everyone), because = links[0]
        if share < MIN_LIFT * everyone:
            continue
        ideas.append({"champion": name, "because": because, "share": share, "everyone": everyone,
                      "fit": _fit(name, role, ref, found)})
    return {"pool": pool, "try": ideas[:3]}


def _fit(name: str, role: str, ref: dict, found: list[dict]) -> str | None:
    """How this champion's games usually differ in a habit the report names."""
    for f in found:
        table = ref["habits"][f["key"]][role]
        offset = table["champion"].get(name, 0.0)
        step = offset * BY_KEY[f["key"]].better / table["player_sd"]
        fact = HABIT[f["key"]]["champion"][offset > 0]
        if f["cue"] and abs(step) >= 0.5:
            return f"{fact} That makes it {'an easier' if step > 0 else 'a harder'} place to work on your habit."
        if not f["cue"] and step >= 0.5:
            return f"{fact} You already do that well."
    return None


def build(saved: list[dict], puuid: str, tier: str, ref: dict, label: str,
          role: str | None = None, season: str | None = None, normals: bool = False) -> dict:
    """`saved` is a list of {"match", "timeline"} as Riot returns them.

    The role is the player's most played unless given. `season` is the first
    part of the patch, such as "15", and keeps only that season's games.
    Normal draft games count only with `normals`: the comparison is all ranked.
    """
    saved = [s for s in saved if normals or s["match"]["info"]["queueId"] == 420]
    if season:
        saved = [s for s in saved if s["match"]["info"]["gameVersion"].split(".")[0] == season]
    flat = [(r, s) for s in saved for r in rows(s["match"], s["timeline"], puuid)]
    if not flat:
        raise ValueError("no ranked solo games of 15 minutes or more")
    played = Counter(r["role"] for r, _ in flat)
    role = role or played.most_common(1)[0][0]
    if played[role] < MIN_REPORT_GAMES:
        raise ValueError(f"only {played[role]} games as {ROLE[role]}; need {MIN_REPORT_GAMES}")
    if tier not in ref["curves"][role]:
        raise ValueError(f"no comparison games for {tier}")
    flat = sorted((x for x in flat if x[0]["role"] == role), key=lambda x: x[0]["start"])
    d = pd.DataFrame([r for r, _ in flat])
    value = ValueModel(np.array(ref["value"])) if ref.get("value") else None
    games = [moments.Game(s, puuid, value) for _, s in flat]

    seen = [c for k in HABIT if (c := compare(d, k, tier, ref)) and matters(k, role, ref)]
    for c in seen:
        c["priority"] = c["steps"] * matters(c["key"], role, ref)
    stated = [c for c in seen if c["sure"] >= SURE and abs(c["steps"]) >= NOTABLE]
    weak = sorted((c for c in stated if c["steps"] < 0), key=lambda c: c["priority"])
    strong = sorted((c for c in stated if c["steps"] > 0), key=lambda c: -c["priority"])
    focus = [finding(c, d, tier, ref, games, True) for c in weak[:2]]
    good = [finding(c, d, tier, ref, games, False) for c in strong[:2]]
    # Deaths can't separate ranks: in a matched game every death is someone
    # else's kill, so each rank averages about the same. A player far outside
    # normal is still told, with the page saying the effect on rank is unproven.
    c = None if matters("time_dead", role, ref) else compare(d, "time_dead", tier, ref)
    far = c and c["repeats"] >= MIN_RELIABILITY and c["steps"] <= -FAR and c["sure"] >= FAR_SURE
    unusual = [finding(c, d, tier, ref, games, True)] if far else []
    named = {f["key"] for f in focus + good}

    used = sorted({m["game"] for f in focus + unusual for m in f["moments"]})
    up = next_tier(tier, ref["tiers"])
    return {
        "schema": "howl.player_report/1",
        "illustrative": False,
        "player": {"label": label, "role": role, "role_name": ROLE[role], "tier": tier,
                   "next_tier": up if up in ref["curves"][role] else None,
                   "games": len(d), "wins": int(d.won.sum()),
                   "normals": sum(s["match"]["info"]["queueId"] == 400 for _, s in flat), "other_games": len(saved) - len(d),
                   "patches": patch_order(d.patch)},
        "focus": focus,
        "unusual": unusual,
        "strengths": good,
        "ordinary": [{"name": HABIT[c["key"]]["name"], "you": show(c["key"], c["you"]),
                      "peers": show(c["key"], c["peers"])}
                     for c in sorted(seen, key=lambda c: c["priority"]) if c["key"] not in named],
        "unproven": [NOT_A_HABIT[k] for k in NOT_A_HABIT
                     if ref["habits"].get(k, {}).get(role, {}).get("reliability20", 1) < MIN_RELIABILITY],
        "curve": cs_curve(d, tier, ref) if role != "UTILITY" else None,
        "champions": champions(d, tier, ref, focus + good),
        "deaths": [{"game": i, "t": x[0], "x": x[1], "y": x[2], "deep": bool(x[5])}
                   for i, log in enumerate(d.death_log) for x in log],
        "games": [{"champion": r.champion, "rival": r.rival, "won": bool(r.won), "minutes": round(r.minutes),
                   "deaths": int(r.deaths), "side": "blue" if g.team == 100 else "red", "seat": g.pid}
                  for r, g in zip(d.itertuples(), games)],
        "replays": {str(i): _replay(flat[i][1], f"game-{i + 1}") for i in used},
        "evidence": {"games": ref["games"] + sum(s["games"] for s in ref.get("seasons", {}).values()),
                     "patches": patch_order(ref["patches"] + [p for s in ref.get("seasons", {}).values()
                                                              for p in s["patches"]]),
                     # Riot changes when minions spawn and what gold is worth
                     # between seasons, so old averages can mislead.
                     "same_season": {p.split(".")[0] for p in d.patch}
                     <= {p.split(".")[0] for p in ref["patches"]} | set(ref.get("seasons", {}))},
    }


def _replay(saved: dict, name: str) -> dict:
    r = compact_replay(saved["match"], saved["timeline"])
    return r | {"matchId": name}    # Riot's id would lead back to all ten players


def check_findings(df: pd.DataFrame, ref: dict, players: int = 400) -> dict:
    """Would the report say the same thing from different games?

    Each player's games are split into odd and even. What the odd half states
    is looked up in the even half, which had no part in stating it.
    """
    n = df.groupby(["player", "role"]).size()
    many = n[n >= 2 * MIN_REPORT_GAMES].sample(frac=1, random_state=0).index[:players]
    by = df[df.player.isin({p for p, _ in many})].groupby(["player", "role"])
    held = total = silent = same_top = tops = 0
    chance = []
    for who in many:
        d = by.get_group(who).sort_values("start")
        tier, role = d.tier.iloc[0], who[1]
        halves = []
        for part in (d.iloc[::2], d.iloc[1::2]):
            cs = [c for k in HABIT if (c := compare(part, k, tier, ref)) and matters(k, role, ref)]
            halves.append({c["key"]: c | {"priority": c["steps"] * matters(c["key"], role, ref)} for c in cs})
        a, b = halves
        said = [c for c in a.values() if c["sure"] >= SURE and abs(c["steps"]) >= NOTABLE and c["key"] in b]
        silent += not any(c["steps"] < 0 for c in said)
        for c in said:
            total += 1
            held += c["steps"] * b[c["key"]]["steps"] > 0
        weak = [c for c in said if c["steps"] < 0]
        if weak and b:
            top = min(weak, key=lambda c: c["priority"])["key"]
            order = sorted(b, key=lambda k: b[k]["priority"])
            tops += 1
            same_top += top in order[:2]
            chance.append(2 / len(order))
    return {"players": len(many), "statements": total, "held_up": round(held / max(1, total), 3),
            "no_weak_habit": round(silent / max(1, len(many)), 3),
            "main_in_other_halfs_top_two": round(same_top / max(1, tops), 3),
            "by_chance": round(float(np.mean(chance)), 3) if chance else None}
