"""Load raw match-v5 timelines: all ten players, with health, mana and events.

Reads the same raw_matches.db as item_jobs, without writing to it.
"""
from __future__ import annotations

import gzip
import json
import sqlite3
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from .rift import own_view
from .table import ORNN, ROLES, Minutes, add_visits

RANKED_SOLO = 420
MIN_GAME_S = 15 * 60
NEAR = 2500              # close enough to join a fight
OBJECTIVES = ["kills", "towers", "inhibitors", "dragons", "barons", "voidgrubs", "heralds"]
MONSTERS = {"DRAGON": "dragons", "BARON_NASHOR": "barons", "HORDE": "voidgrubs", "RIFTHERALD": "heralds"}


def _team_events(events: list[dict]) -> dict[str, list[tuple[int, int]]]:
    """(time, side that gained) per objective; side 0 is blue."""
    out: dict[str, list[tuple[int, int]]] = {o: [] for o in OBJECTIVES}
    for e in events:
        kind = e["type"]
        if kind == "CHAMPION_KILL" and e.get("killerId"):
            out["kills"].append((e["timestamp"], int(e["killerId"] > 5)))
        elif kind == "BUILDING_KILL":
            # teamId is the side that lost the building.
            name = "towers" if e["buildingType"] == "TOWER_BUILDING" else "inhibitors"
            out[name].append((e["timestamp"], int(e["teamId"] == 100)))
        elif kind == "ELITE_MONSTER_KILL" and e.get("killerTeamId") in (100, 200):
            if e["monsterType"] in MONSTERS:
                out[MONSTERS[e["monsterType"]]].append((e["timestamp"], int(e["killerTeamId"] == 200)))
    return out


def _spending(events: list[dict]) -> dict[int, list[int]]:
    """Times each player bought something and kept it."""
    out: dict[int, list[tuple[int, int]]] = {}
    for e in events:
        pid = e.get("participantId")
        if e["type"] == "ITEM_PURCHASED":
            out.setdefault(pid, []).append((e["timestamp"], e["itemId"]))
        elif e["type"] == "ITEM_UNDO" and e.get("beforeId"):
            rows = out.get(pid, [])
            for i in range(len(rows) - 1, -1, -1):
                if rows[i][1] == e["beforeId"]:
                    del rows[i]
                    break
    return {k: [ts for ts, _ in v] for k, v in out.items()}


def rows(match: dict, timeline: dict) -> dict[str, np.ndarray] | None:
    """One game's minute rows for all ten players, or None if it can't be used."""
    info, frames = match["info"], timeline["info"]["frames"]
    parts = {p["participantId"]: p for p in info["participants"]}
    if (len(parts) != 10 or info.get("mapId", 11) != 11 or info["queueId"] != RANKED_SOLO
            or info["gameDuration"] < MIN_GAME_S or len(frames) < 3
            or any(p.get("teamPosition") not in ROLES for p in parts.values())):
        return None
    events = [e for f in frames for e in f["events"]]
    stamps = np.array([f["timestamp"] for f in frames])
    team = {o: np.stack([np.searchsorted(np.sort([ts for ts, s in v if s == side]), stamps, side="right")
                         for side in (0, 1)]) for o, v in _team_events(events).items()}
    bought = _spending(events)
    f = [[fr["participantFrames"][str(k)] for k in range(1, 11)] for fr in frames]
    get = lambda *path: np.array([[_walk(p, path) for p in fr] for fr in f], float)
    gold, x, y = get("totalGold"), get("position", "x"), get("position", "y")
    health = get("championStats", "health")
    share = health / np.maximum(1, get("championStats", "healthMax"))
    pool = get("championStats", "powerMax")
    # Champions without mana never have to go home for it.
    mana = np.where(pool > 0, get("championStats", "power") / np.maximum(1, pool), 1.0)
    team_gold = gold[:, :5].sum(1) - gold[:, 5:].sum(1)
    gap = np.hypot(x[:, :, None] - x[:, None, :], y[:, :, None] - y[:, None, :])
    ally = np.arange(10)[:, None] // 5 == np.arange(10)[None] // 5
    up = health > 0          # the dead show no health, and stay where they fell
    kda = {name: np.zeros((len(frames), 10)) for name in ("kills", "deaths", "assists")}
    for e in events:
        if e["type"] != "CHAMPION_KILL":
            continue
        i = np.searchsorted(stamps, e["timestamp"])
        for name, ids in (("kills", [e.get("killerId", 0)]), ("deaths", [e["victimId"]]),
                          ("assists", e.get("assistingParticipantIds", []))):
            for pid in ids:
                if pid:
                    kda[name][i:, pid - 1] += 1
    xp = get("xp")
    out: dict[str, list] = {}
    for k in range(10):
        me, side = parts[k + 1], k // 5
        if me["championId"] == ORNN:
            continue
        rival = next(p["participantId"] - 1 for p in parts.values()
                     if p["teamId"] != me["teamId"] and p["teamPosition"] == me["teamPosition"])
        ox, oy = own_view(x[:, k], y[:, k], side == 0)
        buys = np.asarray(bought.get(k + 1, []), float)
        # Purchases in the minute that ends at each mark.
        n = np.diff(np.searchsorted(np.sort(buys), stamps, side="right"), prepend=0)
        others = np.arange(10) != k
        cols = {
            "slot": np.full(len(frames), k), "role": np.full(len(frames), ROLES.index(me["teamPosition"])),
            "champion": np.full(len(frames), me["championId"]), "minute": np.round(stamps / 60000),
            "blue": np.full(len(frames), side == 0), "won": np.full(len(frames), bool(me["win"])),
            "x": ox, "y": oy, "total_gold": gold[:, k], "gold": get("currentGold")[:, k], "xp": xp[:, k],
            "level": get("level")[:, k], "cs": get("minionsKilled")[:, k] + get("jungleMinionsKilled")[:, k],
            "dealt": get("damageStats", "totalDamageDoneToChampions")[:, k],
            "taken": get("damageStats", "totalDamageTaken")[:, k],
            **{name: v[:, k] for name, v in kda.items()},
            "lane_gold": gold[:, k] - gold[:, rival], "lane_xp": xp[:, k] - xp[:, rival],
            "team_gold": team_gold * (1 if side == 0 else -1),
            **{f"team_{o}": v[side] for o, v in team.items()},
            **{f"enemy_{o}": v[1 - side] for o, v in team.items()},
            "purchases": n, "health": share[:, k], "mana": mana[:, k],
            "allies_near": ((gap[:, k] < NEAR) & ally[k] & others & up).sum(1),
            "enemies_near": ((gap[:, k] < NEAR) & ~ally[k] & up).sum(1),
            "allies_dead": (~up & ally[k] & others).sum(1), "enemies_dead": (~up & ~ally[k]).sum(1),
        }
        for name, v in cols.items():
            out.setdefault(name, []).append(np.asarray(v, np.float32))
    return {name: np.concatenate(v) for name, v in out.items()} | {"id": match["metadata"]["matchId"]}


def _walk(d, path):
    for p in path:
        d = d[p]
    return d


def _parse(row: tuple[bytes, bytes]) -> dict | None:
    try:
        return rows(*(json.loads(gzip.decompress(b)) for b in row))
    except (KeyError, StopIteration):  # incomplete record from Riot
        return None


def combine(games: list[dict]) -> Minutes:
    names = [n for n in games[0] if n != "id"]
    c = {n: np.concatenate([g[n] for g in games]) for n in names}
    size = [len(g["slot"]) for g in games]
    c["match"] = np.repeat(np.arange(len(games)), size)
    c["player_game"] = c["match"] * 10 + c.pop("slot").astype(np.int64)
    c["champion"] = np.unique(c["champion"], return_inverse=True)[1]
    for n in ("role", "blue", "won"):
        c[n] = c[n].astype(int if n == "role" else bool)
    # Purchases are recorded exactly here, so gold moves aren't needed.
    c["spent"] = c.pop("purchases") * 1000.0
    t = Minutes(c)
    add_visits(t)
    return t


def load(raw_db: str | Path, *, limit: int | None = None, workers: int = 4) -> Minutes:
    # immutable: the database may sit on a read-only mount, where WAL can't open.
    conn = sqlite3.connect(f"{Path(raw_db).resolve().as_uri()}?mode=ro&immutable=1", uri=True)
    q = conn.execute("SELECT match_json, timeline_json FROM raw_matches WHERE timeline_json IS NOT NULL"
                     + (f" LIMIT {int(limit)}" if limit else ""))
    games: list[dict] = []
    with Pool(workers) as pool:
        # In batches: a pool reads its whole input ahead, which is gigabytes here.
        while batch := q.fetchmany(1000):
            games += [g for g in pool.map(_parse, batch, chunksize=32) if g]
            print(f"kept {len(games)} games", flush=True)
    games.sort(key=lambda g: g["id"])
    return combine(games)
