"""One Riot match + timeline -> what each of the ten players did in it.

Every number here is recorded by Riot, except where a comment says otherwise.
Positions between minute marks are never guessed: deaths carry their own exact
position, everything else is read at a minute mark.
"""
from __future__ import annotations

from bisect import bisect_right
from math import hypot

from item_jobs.extract import ROLES, patch_of

LANE_END = 14 * 60_000          # turret plates fall
TRADE_MS = 15_000               # an enemy death this close to yours is a trade
OBJECTIVE_MS = 60_000           # an enemy objective this soon after your death
AGAIN_MS = 180_000              # two deaths closer than this are a chain
FIGHT_GAP_MS = 15_000           # kills closer than this belong to one fight
MAP = 14870                     # the map is a square this wide; blue base at 0,0
CONTROL_WARD = 2055
BIG = {"DRAGON", "BARON_NASHOR", "RIFTHERALD", "ATAKHAN"}


def _team(pid: int) -> int:
    return 0 if pid <= 5 else 1


def fights(kills: list[dict]) -> list[list[dict]]:
    """Champion kills grouped into fights of three or more deaths."""
    groups: list[list[dict]] = []
    for k in kills:
        if groups and k["timestamp"] - groups[-1][-1]["timestamp"] <= FIGHT_GAP_MS:
            groups[-1].append(k)
        else:
            groups.append([k])
    return [g for g in groups if len(g) >= 3]


def deaths(info: dict, pid: int, jungler: int | None) -> list[dict]:
    """Each death of one player with what surrounded it."""
    frames = info["frames"]
    events = [e for f in frames for e in f["events"]]
    kills = [e for e in events if e["type"] == "CHAMPION_KILL"]
    big = [e for e in events if e["type"] == "ELITE_MONSTER_KILL" and e["monsterType"] in BIG]
    shops = [e["timestamp"] for e in events
             if e["type"] == "ITEM_PURCHASED" and e.get("participantId") == pid]
    stamps = [f["timestamp"] for f in frames]
    team, out, last = _team(pid), [], None
    for k in kills:
        if k["victimId"] != pid:
            continue
        t = k["timestamp"]
        involved = {x for x in [k.get("killerId", 0), *k.get("assistingParticipantIds", [])] if x}
        depth = (k["position"]["x"] + k["position"]["y"]) / (2 * MAP)
        i = bisect_right(stamps, t) - 1
        # Gold in the pocket at the last minute mark, unless they shopped since.
        gold = None if any(stamps[i] <= s <= t for s in shops) else \
            frames[i]["participantFrames"][str(pid)]["currentGold"]
        lost = next((b for b in big if 0 <= b["timestamp"] - t <= OBJECTIVE_MS
                     and b.get("killerTeamId") == (200 if team == 0 else 100)), None)
        out.append({
            "t": t,
            "x": k["position"]["x"], "y": k["position"]["y"],
            "enemies": len(involved),
            "by": sorted(involved),
            "ganked": t < LANE_END and jungler in involved,
            "traded": any(abs(o["timestamp"] - t) <= TRADE_MS and _team(o["victimId"]) != team
                          for o in kills),
            "deep": (depth if team == 0 else 1 - depth) > 0.55,
            "again": last is not None and t - last <= AGAIN_MS,
            "objective": lost["monsterType"] if lost else None,
            "gold": gold,
            "shutdown": k.get("shutdownBounty", 0),
        })
        last = t
    return out


def usable(match: dict, timeline: dict) -> bool:
    info = match["info"]
    return (len(info["participants"]) == 10 and info.get("mapId", 11) == 11
            and info["queueId"] in (420, 400) and info["gameDuration"] >= 15 * 60
            and len(timeline["info"]["frames"]) > 15
            and all(p.get("teamPosition") in ROLES for p in info["participants"]))


def rows(match: dict, timeline: dict, only: str | None = None) -> list[dict]:
    """One flat row per player. Counts, not rates, so habits can be redefined later."""
    if not usable(match, timeline):
        return []
    info, tl = match["info"], timeline["info"]
    frames, people = tl["frames"], {p["participantId"]: p for p in info["participants"]}
    events = [e for f in frames for e in f["events"]]
    kills = [e for e in events if e["type"] == "CHAMPION_KILL"]
    brawls = [g for g in fights(kills) if g[0]["timestamp"] >= LANE_END]
    end = frames[-1]["timestamp"]

    def seat(team: int, role: str) -> int | None:
        return next((i for i, p in people.items()
                     if _team(i) == team and p["teamPosition"] == role), None)

    def at(minute: int, pid: int) -> dict:
        return frames[min(minute, len(frames) - 1)]["participantFrames"][str(pid)]

    def cs(minute: int, pid: int) -> int:
        f = at(minute, pid)
        return f["minionsKilled"] + f["jungleMinionsKilled"]

    out = []
    for pid, p in people.items():
        if only and p["puuid"] != only:
            continue
        team, role = _team(pid), p["teamPosition"]
        rival = seat(1 - team, role)
        dead = deaths(tl, pid, seat(1 - team, "JUNGLE"))
        late = [d for d in dead if d["t"] >= LANE_END]
        mine = [k for k in kills if k.get("killerId") == pid or pid in k.get("assistingParticipantIds", [])]
        team_kills = sum(1 for k in kills if _team(k["victimId"]) != team)
        # A dead player can't join, so those fights don't count against anyone.
        # Riot records time dead only in total: 45 s stands in for it here.
        open_fights = [g for g in brawls if not any(
            g[0]["timestamp"] - 45_000 <= d["t"] < g[0]["timestamp"] for d in dead)]
        joined = sum(1 for g in open_fights if any(
            k["victimId"] == pid or k.get("killerId") == pid
            or pid in k.get("assistingParticipantIds", []) for k in g))
        mid = min(25, len(frames) - 2)
        wards = [e for e in events if e["type"] == "WARD_PLACED" and e.get("creatorId") == pid
                 and e.get("wardType") != "UNDEFINED"]
        marks = [f["participantFrames"] for f in frames[15:-1]]
        near = depth = 0
        for m in marks:
            me = m[str(pid)]["position"]
            pals = sum(1 for i in people if i != pid and _team(i) == team
                       and hypot(m[str(i)]["position"]["x"] - me["x"], m[str(i)]["position"]["y"] - me["y"]) < 3000)
            near += pals >= 2
            d = (me["x"] + me["y"]) / (2 * MAP)
            depth += (d if team == 0 else 1 - d) > 0.55
        pocket = [f["participantFrames"][str(pid)]["currentGold"] for f in frames[6:-1]]
        # The first shop visit after leaving the fountain; the 0:00 shop is not a recall.
        back = next((e["timestamp"] for e in events if e["type"] == "ITEM_PURCHASED"
                     and e.get("participantId") == pid and e["timestamp"] > 120_000), None)
        dmg = sum(q["totalDamageDealtToChampions"] for i, q in people.items() if _team(i) == team)
        gold = sum(q["goldEarned"] for i, q in people.items() if _team(i) == team)
        out.append({
            "match": match["metadata"]["matchId"], "player": p["puuid"],
            "patch": patch_of(info["gameVersion"]), "start": info["gameStartTimestamp"],
            "champion": p["championName"], "role": role, "rival": people[rival]["championName"] if rival else "",
            "won": bool(p["win"]), "minutes": round(end / 60_000, 2),
            "cs10": cs(10, pid), "cs14": cs(14, pid),
            "cs_mid": cs(mid, pid) - cs(14, pid), "mid_minutes": max(0, mid - 14),
            "cs_curve": [cs(m, pid) for m in range(1, min(31, len(frames) - 1))],
            "marks": len(marks), "marks_grouped": near, "marks_deep": depth,
            "pocket": round(sum(pocket) / max(1, len(pocket))),
            "first_back": round(back / 1000) if back else None,
            "team_gold14": sum((1 if _team(i) == team else -1) * at(14, i)["totalGold"] for i in people),
            "time_dead": p["totalTimeSpentDead"],
            # second, x, y, enemies involved, traded, deep, gold in pocket (-1 unknown), in lane phase to a gank
            "death_log": [[d["t"] // 1000, d["x"], d["y"], d["enemies"], int(d["traded"]), int(d["deep"]),
                           -1 if d["gold"] is None else d["gold"], int(d["ganked"])] for d in dead],
            "gold10": at(10, pid)["totalGold"] - at(10, rival)["totalGold"],
            "gold14": at(14, pid)["totalGold"] - at(14, rival)["totalGold"],
            "xp10": at(10, pid)["xp"] - at(10, rival)["xp"],
            "deaths": len(dead),
            "lane_deaths": len(dead) - len(late),
            "ganked": sum(d["ganked"] for d in dead),
            "alone_deaths": sum(d["enemies"] <= 1 for d in dead if d["t"] < LANE_END),
            "late_deaths": len(late),
            "caught": sum(d["enemies"] >= 2 and not d["traded"] for d in late),
            "deep_deaths": sum(d["deep"] for d in late),
            "again": sum(d["again"] for d in dead),
            "objective_deaths": sum(d["objective"] is not None for d in dead),
            "rich_deaths": sum((d["gold"] or 0) >= 1300 for d in dead),
            "shutdown_gold": sum(d["shutdown"] for d in dead),
            "fights": len(open_fights), "fights_joined": joined,
            "kills": p["kills"], "assists": p["assists"], "team_kills": team_kills,
            "early_takedowns": sum(k["timestamp"] < LANE_END for k in mine),
            "wards": len(wards),
            "wards_cleared": sum(e["type"] == "WARD_KILL" and e.get("killerId") == pid for e in events),
            "control_wards": sum(e["type"] == "ITEM_PURCHASED" and e.get("participantId") == pid
                                 and e["itemId"] == CONTROL_WARD for e in events),
            "plates": sum(e["type"] == "TURRET_PLATE_DESTROYED" and e.get("killerId") == pid for e in events),
            "tower_damage": p["damageDealtToTurrets"],
            "damage_share": round(p["totalDamageDealtToChampions"] / max(1, dmg), 4),
            "gold_share": round(p["goldEarned"] / max(1, gold), 4),
            "physical": p["physicalDamageDealtToChampions"], "magic": p["magicDamageDealtToChampions"],
            "taken_per_min": round(p["totalDamageTaken"] / max(1, end / 60_000)),
            "cc": p["timeCCingOthers"],
        })
    return out
