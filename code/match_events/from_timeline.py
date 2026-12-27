"""Convert a Riot match-v5 timeline (optionally plus its match JSON) into
the howl match-event schema.

What the timeline cannot see is marked `absent` in coverage, never filled
with zeros: no ability casts, no movement between minute frames, no damage
events, no fog, no ward positions, no cooldowns.

Usage:
    python -m match_events.from_timeline TIMELINE.json [--match MATCH.json] [-o OUT.json]
"""

from __future__ import annotations

import argparse
import json
import sys

from .schema import new_document, unit_for_pid, validate

_WARD_TYPES = {
    "YELLOW_TRINKET": "stealth_trinket",
    "SIGHT_WARD": "stealth",
    "CONTROL_WARD": "control",
    "BLUE_TRINKET": "farsight",
    "TEEMO_MUSHROOM": "teemo_mushroom",
    "UNDEFINED": "unknown",
}


def _pos(p):
    return {"x": p["x"], "y": p["y"]} if p else None


def _team_for_pid(pid: int) -> int:
    # match-v5 convention: participants 1-5 are team 100, 6-10 team 200.
    return 100 if pid <= 5 else 200


def convert(timeline: dict, match: dict | None = None) -> dict:
    info = timeline["info"]
    meta = timeline.get("metadata", {})
    interval_s = info.get("frameInterval", 60000) / 1000.0

    doc = new_document(
        "riot_timeline",
        dataset="riot_match_v5",
        match_id=meta.get("matchId"),
        game_id=info.get("gameId"),
        patch=(match or {}).get("info", {}).get("gameVersion"),
    )

    cov = doc["coverage"]
    for ch in ("positions", "health", "mana", "gold", "xp_level", "cs", "champion_stats"):
        cov[ch] = {"status": "sampled", "interval_s": interval_s}
    for ch in ("item_actions", "skill_points", "kills", "objectives"):
        cov[ch] = {"status": "full"}
    cov["wards"] = {"status": "partial",
                    "notes": "placement/kill times and owner only; no positions or ward lifetime"}
    cov["damage"] = {"status": "absent",
                     "notes": "only per-death recaps, kept on champion_kill.damage_recap"}
    # movement_orders, ability_casts, basic_attacks, cooldowns, unit_deaths,
    # fog, minion_spawns stay absent.

    # participants
    match_parts = {p["participantId"]: p for p in (match or {}).get("info", {}).get("participants", [])}
    for p in info.get("participants", []):
        pid = p["participantId"]
        mp = match_parts.get(pid, {})
        doc["participants"].append({
            "pid": pid,
            "team": mp.get("teamId", _team_for_pid(pid)),
            "team_source": "match" if "teamId" in mp else "pid_convention",
            "champion": mp.get("championName"),
            "puuid": p.get("puuid"),
            "riot_id": (f"{mp['riotIdGameName']}#{mp.get('riotIdTagline', '')}"
                        if mp.get("riotIdGameName") else None),
            "net_id": None,
        })

    # samples + events
    events = []
    for frame in info["frames"]:
        t = frame["timestamp"] / 1000.0
        for pid_s, pf in sorted(frame.get("participantFrames", {}).items(), key=lambda kv: int(kv[0])):
            cs = pf.get("championStats", {})
            doc["samples"].append({
                "t": t,
                "pid": int(pid_s),
                "pos": _pos(pf.get("position")),
                "hp": cs.get("health"),
                "hp_max": cs.get("healthMax"),
                "mana": cs.get("power"),
                "mana_max": cs.get("powerMax"),
                "gold": pf.get("currentGold"),
                "total_gold": pf.get("totalGold"),
                "xp": pf.get("xp"),
                "level": pf.get("level"),
                "cs": pf.get("minionsKilled"),
                "jungle_cs": pf.get("jungleMinionsKilled"),
                "stats": cs or None,
                "approx": False,
            })
        for e in frame.get("events", []):
            ev = _convert_event(e)
            if ev is not None:
                events.append(ev)

    events.sort(key=lambda e: e["t"])  # stable: keeps Riot order within a timestamp
    doc["events"] = events

    end = next((e for e in reversed(events) if e["type"] == "game_end"), None)
    winner = end.get("winning_team") if end else None
    if winner is None and match:
        winner = next((t["teamId"] for t in match["info"].get("teams", []) if t.get("win")), None)
    cov["match_result"] = ({"status": "full"} if winner is not None else
                           {"status": "absent", "notes": "no GAME_END event and no match JSON"})
    doc["result"] = {
        "winning_team": winner,
        "duration_s": end["t"] if end else (info["frames"][-1]["timestamp"] / 1000.0),
    }
    return doc


def _convert_event(e: dict) -> dict | None:
    t = e["timestamp"] / 1000.0
    typ = e["type"]
    pid = e.get("participantId")
    if typ == "ITEM_PURCHASED":
        return {"t": t, "type": "item_purchase", "pid": pid, "item_id": e["itemId"]}
    if typ == "ITEM_SOLD":
        return {"t": t, "type": "item_sell", "pid": pid, "item_id": e["itemId"]}
    if typ == "ITEM_DESTROYED":
        return {"t": t, "type": "item_destroy", "pid": pid, "item_id": e["itemId"]}
    if typ == "ITEM_UNDO":
        return {"t": t, "type": "item_undo", "pid": pid,
                "before_item_id": e.get("beforeId"), "after_item_id": e.get("afterId"),
                "gold_gain": e.get("goldGain")}
    if typ == "SKILL_LEVEL_UP":
        return {"t": t, "type": "skill_level_up", "pid": pid, "slot": e["skillSlot"],
                "level_up_type": e.get("levelUpType")}
    if typ == "LEVEL_UP":
        return {"t": t, "type": "level_up", "pid": pid, "level": e["level"]}
    if typ == "WARD_PLACED":
        return {"t": t, "type": "ward_placed", "pid": e.get("creatorId") or None,
                "ward_type": _WARD_TYPES.get(e.get("wardType"), "unknown"), "pos": None}
    if typ == "WARD_KILL":
        return {"t": t, "type": "ward_killed", "killer_pid": e.get("killerId") or None,
                "ward_type": _WARD_TYPES.get(e.get("wardType"), "unknown"), "pos": None}
    if typ == "CHAMPION_KILL":
        return {"t": t, "type": "champion_kill", "victim_pid": e["victimId"],
                "killer_pid": e.get("killerId") or None,  # 0 = executed by non-champion
                "assist_pids": e.get("assistingParticipantIds", []),
                "pos": _pos(e.get("position")), "bounty": e.get("bounty"),
                "shutdown_bounty": e.get("shutdownBounty"),
                "damage_recap": {"dealt_to_victim": e.get("victimDamageReceived"),
                                 "dealt_by_victim": e.get("victimDamageDealt")}}
    if typ == "ELITE_MONSTER_KILL":
        return {"t": t, "type": "elite_monster_kill",
                "monster": (e.get("monsterSubType") or e.get("monsterType", "")).lower(),
                "killer_pid": e.get("killerId") or None, "team": e.get("killerTeamId"),
                "assist_pids": e.get("assistingParticipantIds", []),
                "pos": _pos(e.get("position"))}
    if typ == "BUILDING_KILL":
        return {"t": t, "type": "building_kill",
                "building": (e.get("towerType") or e.get("buildingType", "")).lower(),
                "team": e.get("teamId"), "lane": (e.get("laneType") or "").lower() or None,
                "killer_pid": e.get("killerId") or None,
                "assist_pids": e.get("assistingParticipantIds", []),
                "pos": _pos(e.get("position"))}
    if typ == "TURRET_PLATE_DESTROYED":
        return {"t": t, "type": "turret_plate", "team": e.get("teamId"),
                "lane": (e.get("laneType") or "").lower() or None,
                "killer_pid": e.get("killerId") or None, "pos": _pos(e.get("position"))}
    if typ in ("PAUSE_END", "PAUSE_START"):
        return {"t": t, "type": "pause", "phase": typ.split("_")[1].lower(),
                "real_timestamp_ms": e.get("realTimestamp")}
    if typ == "GAME_END":
        return {"t": t, "type": "game_end", "winning_team": e.get("winningTeam"),
                "real_timestamp_ms": e.get("realTimestamp")}
    if typ == "CHAMPION_SPECIAL_KILL":
        return None  # first blood, multikill: recomputable from champion_kill sequence
    # Objective bounties, dragon soul, transforms and whatever Riot adds next:
    # not modelled yet, kept as written so nothing is silently lost.
    return {"t": t, "type": "other", "source_type": typ, "raw": e}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("timeline")
    ap.add_argument("--match")
    ap.add_argument("-o", "--out")
    a = ap.parse_args(argv)
    with open(a.timeline) as f:
        tl = json.load(f)
    match = None
    if a.match:
        with open(a.match) as f:
            match = json.load(f)
    doc = convert(tl, match)
    errs = validate(doc)
    if errs:
        print("\n".join(errs[:20]), file=sys.stderr)
        sys.exit(1)
    out = open(a.out, "w") if a.out else sys.stdout
    json.dump(doc, out)
    if a.out:
        out.close()


if __name__ == "__main__":
    main()
