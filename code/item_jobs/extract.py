"""Turn a Riot match + timeline into win-probability states and item decisions.

A decision is one completed item, described at two moments, both minute marks:

- purchase: just before the item is completed. The parts are often already
  bought, so the choice is mostly made and the board already includes them.
- first_part: just before the first part that went into the item is bought,
  while the choice is still open. Unfinished items are never seen, at either
  moment, and matter more here because more can go wrong in between.

Training scores both. The replay pauses on whichever one the model used.
"""
from __future__ import annotations

from bisect import bisect_right
from dataclasses import dataclass

import numpy as np

from .jobs import JOB_INDEX, ItemBook

ROLES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]
# Judge a choice by the board this many minutes after the moment it is described at.
HORIZON_MIN = {"purchase": 4, "first_part": 10}
MIN_GAME_S = 15 * 60
RANKED_SOLO = 420

STATE_FEATURES = [
    "gold", "gold_share", "xp", "kills", "towers", "inhibs", "dragons", "soul", "baron",
]
# What is true about the enemies (and you) when you choose. All of it is on the
# scoreboard or in plain sight, so none of it depends on fog of war.
CONTEXT = [
    "enemy_physical_share", "enemy_armor", "enemy_mr", "enemy_health",
    "enemy_sustain", "own_armor", "own_mr", "ahead", "minute",
]


@dataclass
class Game:
    match_id: str
    patch: str
    minutes: np.ndarray        # (F,)
    states: np.ndarray         # (F, S), blue minus red
    blue_won: bool
    decisions: list[dict]


def patch_of(version: str) -> str:
    return ".".join(version.split(".")[:2])


def _states(info: dict) -> tuple[np.ndarray, np.ndarray]:
    frames = info["frames"]
    events = [e for f in frames for e in f["events"]]
    kills, towers, inhibs, dragons = [], [], [], []
    soul, barons = [], []
    for e in events:
        t = e["timestamp"]
        if e["type"] == "CHAMPION_KILL" and e.get("killerId"):
            kills.append((t, 1 if e["killerId"] <= 5 else -1))
        elif e["type"] == "BUILDING_KILL":
            # teamId is the side that lost the building.
            sign = 1 if e["teamId"] == 200 else -1
            (towers if e["buildingType"] == "TOWER_BUILDING" else inhibs).append((t, sign))
        elif e["type"] == "ELITE_MONSTER_KILL" and e.get("killerTeamId") in (100, 200):
            sign = 1 if e["killerTeamId"] == 100 else -1
            if e["monsterType"] == "DRAGON":
                dragons.append((t, sign))
            elif e["monsterType"] == "BARON_NASHOR":
                barons.append((t, sign))
        elif e["type"] == "DRAGON_SOUL_GIVEN" and e.get("teamId") in (100, 200):
            soul.append((t, 1 if e["teamId"] == 100 else -1))

    def total(rows, now, window=None):
        return sum(s for t, s in rows if t <= now and (window is None or now - t <= window))

    out = np.zeros((len(frames), len(STATE_FEATURES)))
    for i, f in enumerate(frames):
        now, p = f["timestamp"], f["participantFrames"]
        gold = [p[str(k)]["totalGold"] for k in range(1, 11)]
        xp = [p[str(k)]["xp"] for k in range(1, 11)]
        diff = sum(gold[:5]) - sum(gold[5:])
        out[i] = [
            diff / 1000,
            10 * diff / max(1, sum(gold)),
            (sum(xp[:5]) - sum(xp[5:])) / 1000,
            total(kills, now) / 5,
            total(towers, now),
            total(inhibs, now, 300_000),  # inhibitors respawn after five minutes
            total(dragons, now),
            total(soul, now),
            total(barons, now, 180_000),  # Baron buff lasts three minutes
        ]
    return np.array([f["timestamp"] / 60000 for f in frames]), out


def _purchases(info: dict) -> dict[int, list[tuple[int, int]]]:
    """Item purchases per player with undone ones removed."""
    out: dict[int, list[tuple[int, int]]] = {}
    for f in info["frames"]:
        for e in f["events"]:
            pid = e.get("participantId")
            if e["type"] == "ITEM_PURCHASED":
                out.setdefault(pid, []).append((e["timestamp"], e["itemId"]))
            elif e["type"] == "ITEM_UNDO" and e.get("beforeId"):
                rows = out.get(pid, [])
                for i in range(len(rows) - 1, -1, -1):
                    if rows[i][1] == e["beforeId"]:
                        del rows[i]
                        break
    return out


def first_parts(rows: list[tuple[int, int]], book: ItemBook) -> list[int]:
    """For each purchase, when the first part that went into it was bought."""
    held: list[tuple[int, int]] = []  # (item, time of its first part)

    def use(item: int) -> list[int]:
        times = []
        for part in book.parts(item):
            match = next((h for h in held if h[0] == part), None)
            if match:
                held.remove(match)
                times.append(match[1])
            else:
                times += use(part)
        return times

    out = []
    for ts, item in rows:
        out.append(min([ts, *use(item)]))
        held.append((item, out[-1]))
    return out


def _context(frame: dict, pid: int, minute: float) -> list[float]:
    p = frame["participantFrames"]
    enemies = [p[str(k)] for k in (range(6, 11) if pid <= 5 else range(1, 6))]
    phys = sum(e["damageStats"]["physicalDamageDoneToChampions"] for e in enemies)
    magic = sum(e["damageStats"]["magicDamageDoneToChampions"] for e in enemies)
    stats = [e["championStats"] for e in enemies]
    own = p[str(pid)]["championStats"]
    return [
        (phys + 1000) / (phys + magic + 2000),  # starts at half until damage is dealt
        sum(s["armor"] for s in stats) / 5,
        sum(s["magicResist"] for s in stats) / 5,
        sum(s["healthMax"] for s in stats) / 5,
        sum(s["lifesteal"] + s["omnivamp"] + s["physicalVamp"] + s["spellVamp"] for s in stats),
        own["armor"],
        own["magicResist"],
        0.0,  # "ahead" is filled in once the value model exists
        minute,
    ]


def extract(match: dict, timeline: dict, book: ItemBook, *, for_review: bool = False) -> Game | None:
    """None when the game can't teach anything (remake, wrong mode, broken data)."""
    info, tl = match["info"], timeline["info"]
    parts = {p["participantId"]: p for p in info["participants"]}
    if len(parts) != 10 or info.get("mapId", 11) != 11 or len(tl["frames"]) < 3:
        return None
    if not for_review and (info["queueId"] != RANKED_SOLO or info["gameDuration"] < MIN_GAME_S):
        return None

    minutes, states = _states(tl)
    stamps = [f["timestamp"] for f in tl["frames"]]
    decisions = []
    for pid, rows in _purchases(tl).items():
        me = parts.get(pid)
        if me is None or me.get("teamPosition") not in ROLES:
            continue
        slot = 0
        rival = next(
            (q["participantId"] for q in parts.values()
             if q["teamId"] != me["teamId"] and q.get("teamPosition") == me["teamPosition"]),
            pid,
        )

        def moment(ts: int) -> dict:
            i = bisect_right(stamps, ts) - 1
            frame = tl["frames"][i]["participantFrames"]
            mine, theirs = frame[str(pid)], frame[str(rival)]
            return {
                "frame": i,
                "context": _context(tl["frames"][i], pid, float(minutes[i])),
                "lane_gold": (mine["totalGold"] - theirs["totalGold"]) / 1000,
                "own_gold": mine["totalGold"] / 1000,
                "level": mine["level"],
            }

        for (ts, item), started in zip(rows, first_parts(rows, book)):
            job = book.jobs.get(item)
            if job is None:
                continue
            decisions.append({
                "pid": pid,
                "t": ts / 1000,
                "item": item,
                "job": JOB_INDEX[job],
                "slot": min(slot, 4),
                "role": ROLES.index(me["teamPosition"]),
                "champion": me["championName"],
                "player": me["puuid"],
                "sign": 1 if pid <= 5 else -1,
                "purchase": moment(ts),
                "first_part": moment(started),
            })
            slot += 1
    return Game(
        match_id=match["metadata"]["matchId"],
        patch=patch_of(info["gameVersion"]),
        minutes=minutes,
        states=states,
        blue_won=next(p["win"] for p in parts.values() if p["teamId"] == 100),
        decisions=decisions,
    )
