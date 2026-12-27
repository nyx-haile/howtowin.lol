"""Convert decoded replay packets into the howl match-event schema.

Target: the public dataset maknee/league-of-legends-decoded-replay-packets
(Hugging Face, Apache-2.0, patches 12.22-13.02, ~108 GB). Files are
`<patch>/batch_NNN.jsonl.gz`; each line is one match: {"events": [packet, ...]}.
Packet field names follow the dataset's packets.py.

These matches stop mid-game and never say who won. from_labelled_replay.py
reads the same author's older set, which has whole games with winners, and
hands its packets to `convert` below.

Checked on real files: packet shape and order, champion ids and teams, turret
and ward names, state fields, move coordinates. Still marked UNVERIFIED: whose
fog the fog packets describe.

    uv pip install huggingface_hub
    python -m match_events.from_decoded_replay fetch 12_22/batch_001.jsonl.gz
    python -m match_events.from_decoded_replay inspect FILE.jsonl.gz --max-games 3
    python -m match_events.from_decoded_replay convert FILE.jsonl.gz -o out_dir/ --max-games 50

Do not point this at live replay downloads: Riot caps replay downloads at
10/hour per account (patch 26.21) and the dataset is the sanctioned path.
"""

from __future__ import annotations

import argparse
import gzip
import json
import math
import os
import re
import sys
from collections import Counter
from typing import Iterable, Iterator

from . import outcome
from .schema import new_document, unit_for_net_id, unit_for_pid, validate

HF_REPO = "maknee/league-of-legends-decoded-replay-packets"

# The dataset's own reader (PyPI league-of-legends-decoded-replay-packets-gym
# 0.1.2) expects {"CastSpellAns": {...}} with packets.py field names. packets.py
# itself parses {"packet_type": "CastSpellAns", ...}, and the dataset card's
# example uses other field names. Accept all three; `inspect` reports which one
# a file uses.
_FIELD_ALIASES = {
    "caster_net_id": ("caster_net_id", "champion_caster_id", "source_id"),
    "source_net_id": ("source_net_id", "source_id"),
    "target_net_id": ("target_net_id", "target_id"),
    "target_net_ids": ("target_net_ids", "target_ids"),
}

# Replication variable name -> sample field. `inspect` prints every name seen.
REPLICATION_FIELDS = {
    "health": "hp", "mHP": "hp",
    "max_health": "hp_max", "mMaxHP": "hp_max",
    "mana": "mana", "mPAR": "mana",
    "max_mana": "mana_max", "mMaxPAR": "mana_max",
    "gold": "gold", "mGold": "gold",
    "gold_total": "total_gold", "mGoldTotal": "total_gold",
    "exp": "xp", "mExp": "xp",
    "level": "level", "mLevelRef": "level",
    "minions_killed": "cs", "mMinionsKilled": "cs",
    "move_speed": "_move_speed", "mMoveSpeed": "_move_speed",
}

# The same fields by (primary_index, secondary_index), because one champion in
# every match has blank names.
_REPLICATION_INDEX = {
    (32, 0): "hp", (32, 1): "hp_max", (32, 14): "mana", (32, 15): "mana_max",
    (1, 0): "gold", (1, 1): "total_gold", (32, 10): "xp", (32, 27): "level",
    (32, 24): "_move_speed",
}

# Wards arrive as SpawnMinion. The skin tells them apart; both trinkets share a name.
_WARD_SKINS = {
    "jammerdevice": "control",
    "sightward": "stealth",
    "yellowtrinket": "stealth_trinket",
    "bluetrinket": "farsight",
    "perkszombieward": "zombie",
}

# Move paths count from the middle of the map; every other position counts
# from the corner, as Riot's timeline does. Add this to a path to line them up.
_MAP_CENTRE = (7359.0, 7412.0)
_DEFAULT_MOVE_SPEED = 345.0
# Between neighbouring packets a working clock skips half a second at most.
_MAX_CLOCK_GAP_S = 10.0
_MOVES = ("WaypointGroup", "WaypointGroupWithSpeed")

# "Turret_T1_L_03_A": T1 is blue. L and R are the top and bottom lanes; on C,
# the middle, the number also tells the base turrets apart.
_TURRET_NAME = re.compile(r"Turret_T([12])_([LCR])_0(\d)_A")
_LANES = {"L": "top_lane", "C": "mid_lane", "R": "bot_lane"}
_SIDE_TURRETS = {3: "outer_turret", 2: "inner_turret", 1: "base_turret"}
_CENTRE_TURRETS = {
    5: ("outer_turret", "mid_lane"), 4: ("inner_turret", "mid_lane"), 3: ("base_turret", "mid_lane"),
    2: ("nexus_turret", "mid_lane"), 1: ("nexus_turret", "mid_lane"),
    6: ("base_turret", "top_lane"), 7: ("base_turret", "bot_lane"),
}


# ---------------------------------------------------------------- loading

def iter_matches(path: str, max_games: int | None = None) -> Iterator[list[dict]]:
    """Yield each match's raw packet list from a .jsonl or .jsonl.gz file."""
    opener = gzip.open if path.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if max_games is not None and i >= max_games:
                return
            line = line.strip()
            if line:
                yield json.loads(line)["events"]


def normalize_packet(raw: dict) -> tuple[str, dict]:
    """Return (packet_type, fields) for either packet encoding."""
    if "packet_type" in raw:
        body = {k: v for k, v in raw.items() if k != "packet_type"}
        return raw["packet_type"], body
    if len(raw) == 1:
        (typ, body), = raw.items()
        return typ, body if isinstance(body, dict) else {"value": body}
    raise ValueError(f"unrecognised packet shape: keys={list(raw)[:5]}")


def _on_the_clock(packets: Iterable[dict]) -> Iterator[tuple[float, str, dict]]:
    """(time, type, fields) for each packet, in the order the file lists them.

    That is game order, but some patches lose the time of one kind of packet:
    every cast in 13.02 says 0. Those take the time of the packet before them,
    about a tenth of a second off at most.
    """
    clock = 0.0
    for raw in packets:
        typ, body = normalize_packet(raw)
        t = float(body.get("time") or 0.0)
        if clock and t - clock > _MAX_CLOCK_GAP_S:
            raise ValueError(f"the clock stops at {clock:.0f} s and jumps, so event times are unknown")
        clock = max(clock, t)
        yield clock, typ, body


def _get(body: dict, name: str, default=None):
    for k in _FIELD_ALIASES.get(name, (name,)):
        if k in body:
            return body[k]
    return default


def _pos(p) -> dict | None:
    if not p:
        return None
    return {"x": float(p["x"]), "y": float(p.get("z", p.get("y")))}


def _replication_entries(body: dict) -> Iterator[tuple[int, list[dict]]]:
    """(net id, entries) pairs from a Replication packet, empty ones included."""
    data = body.get("net_id_to_replication_datas")
    if data is None:  # the dataset card's example keys net ids next to "time"
        data = {k: v for k, v in body.items() if str(k).isdigit()}
    for nid, entries in data.items():
        entries = [entries] if isinstance(entries, dict) else entries or []
        yield int(nid), [e for e in entries if isinstance(e, dict)]


def _replication_value(data):
    """The dataset's reader expects {"Int": 3} or {"Float": 500.0}; its card shows a bare number."""
    if isinstance(data, dict):
        return next(iter(data.values()), None)
    return data


def hero_state(body: dict, heroes) -> Iterator[tuple[int, str, float]]:
    """(net id, sample field, value) for the mapped variables of these units."""
    for nid, entries in _replication_entries(body):
        if nid not in heroes:
            continue
        for e in entries:
            field = (REPLICATION_FIELDS.get(e.get("name")) if e.get("name") else
                     _REPLICATION_INDEX.get((e.get("primary_index"), e.get("secondary_index"))))
            value = _replication_value(e.get("data"))
            if field and value is not None:
                yield nid, field, value


def _path_pos(p: dict) -> dict:
    return {"x": float(p["x"]) + _MAP_CENTRE[0], "y": float(p["z"]) + _MAP_CENTRE[1]}


def _turret(name: str) -> dict | None:
    """What a turret is, in the words from_timeline uses. None for the fountains."""
    m = _TURRET_NAME.match(name or "")
    if not m:
        return None
    team, side, number = 100 * int(m[1]), m[2], int(m[3])
    building, lane = (_CENTRE_TURRETS[number] if side == "C" else
                      (_SIDE_TURRETS[number], _LANES[side]))
    return {"building": building, "team": team, "lane": lane}


def fetch(filename: str, local_dir: str | None = None) -> str:
    """Download one file from the dataset (needs huggingface_hub + network)."""
    from huggingface_hub import hf_hub_download  # noqa: deferred import
    return hf_hub_download(repo_id=HF_REPO, filename=filename,
                           repo_type="dataset", local_dir=local_dir)


# ---------------------------------------------------------------- convert

def convert(packets: list[dict], *, patch: str | None = None,
            include_non_hero_units: bool = False,
            position_hz: float = 1.0) -> dict:
    doc = new_document("decoded_replay", dataset=HF_REPO, patch=patch,
                       notes="positions between move orders are interpolated "
                             "at constant speed; samples have approx=true")
    timed = list(_on_the_clock(packets))

    # pass 1: identities
    champions = {int(b["net_id"]): b.get("champion") for _, typ, b in timed if typ == "CreateHero"}
    turrets = {int(b["net_id"]): _turret(b.get("name")) for _, typ, b in timed if typ == "CreateTurret"}
    ward_units: dict[int, str] = {}
    net_to_pid = {nid: i + 1 for i, nid in enumerate(sorted(champions))}
    # The game numbers blue's five champions, then red's, like Riot's own
    # participant ids. With any other count there is no telling the sides apart.
    ten = len(champions) == 10
    doc["participants"] = heroes = [
        {"pid": pid, "team": (100 if pid <= 5 else 200) if ten else None,
         "team_source": "net_id_order" if ten else None,
         "champion": champions[nid], "puuid": None,
         "riot_id": None,  # CreateHero.name is the player's name: left out on purpose
         "net_id": nid}
        for nid, pid in net_to_pid.items()]

    def unit(nid) -> str | None:
        nid = int(nid or 0)
        if not nid:
            return None
        return unit_for_pid(net_to_pid[nid]) if nid in net_to_pid else unit_for_net_id(nid)

    def is_hero(nid) -> bool:
        return nid is not None and int(nid) in net_to_pid

    # Most patches lost the id of the unit that moved: paths are filed under
    # their own length, or under one constant. Net ids start at 2**30.
    movers = [int(k) for _, typ, b in timed if typ in _MOVES for k in b.get("waypoints") or {}]
    movers_known = 2 * sum(m >= 2 ** 30 for m in movers) > len(movers)

    # pass 2: events
    events: list[dict] = []
    state: dict[int, dict] = {h["pid"]: {} for h in heroes}
    repl_samples: list[dict] = []
    unmapped_repl: Counter = Counter()
    for t, typ, b in timed:
        if typ in _MOVES:
            for nid_s, path in (b.get("waypoints") or {}).items() if movers_known else ():
                if include_non_hero_units or is_hero(nid_s):
                    events.append({"t": t, "type": "move", "unit": unit(nid_s),
                                   "path": [_path_pos(p) for p in path],
                                   "with_speed": typ.endswith("Speed")})
        elif typ == "CastSpellAns":
            caster = _get(b, "caster_net_id")
            if not is_hero(caster) and not include_non_hero_units:
                continue
            events.append({"t": t, "type": "ability_cast",
                           "pid": net_to_pid.get(int(caster)) if caster is not None else None,
                           "unit": unit(caster),
                           "slot": b.get("slot"), "spell_name": b.get("spell_name"),
                           "level": b.get("level"), "pos": _pos(b.get("source_position")),
                           "target_pos": _pos(b.get("target_position")),
                           "target_end_pos": _pos(b.get("target_end_position")),
                           "target_units": [unit(x) for x in (_get(b, "target_net_ids") or [])],
                           "cooldown": b.get("cooldown"), "mana_cost": b.get("mana_cost"),
                           "windup": b.get("windup_time")})
        elif typ == "BasicAttackPos":
            src = _get(b, "source_net_id")
            if not (include_non_hero_units or is_hero(src) or is_hero(_get(b, "target_net_id"))):
                continue
            events.append({"t": t, "type": "basic_attack", "unit": unit(src),
                           "target_unit": unit(_get(b, "target_net_id")),
                           "pos": _pos(b.get("source_position")),
                           "target_pos": _pos(b.get("target_position"))})
        elif typ == "UnitApplyDamage":
            src, dst = _get(b, "source_net_id"), _get(b, "target_net_id")
            if include_non_hero_units or is_hero(src) or is_hero(dst):
                events.append({"t": t, "type": "damage", "source_unit": unit(src),
                               "target_unit": unit(dst), "amount": b.get("damage"),
                               "damage_type": None})  # not in packet
        elif typ == "DoSetCooldown":
            nid = b.get("net_id")
            if is_hero(nid):
                events.append({"t": t, "type": "cooldown_set", "pid": net_to_pid[int(nid)],
                               "slot": b.get("slot"), "cooldown": b.get("cooldown"),
                               "display_cooldown": b.get("display_cooldown")})
        elif typ in ("EnterFog", "LeaveFog"):
            nid = b.get("net_id")
            if include_non_hero_units or is_hero(nid) or (nid is not None and int(nid) in ward_units):
                # UNVERIFIED: whose fog? Spectator replays likely record one
                # team's view; check with inspect before trusting.
                events.append({"t": t, "type": "fog_enter" if typ == "EnterFog" else "fog_leave",
                               "unit": unit(nid), "viewer_team": None})
        elif typ == "HeroDie":
            nid = b.get("net_id")
            if is_hero(nid):
                events.append({"t": t, "type": "champion_death", "pid": net_to_pid[int(nid)]})
        elif typ in ("NPCDieMapView", "NPCDieMapViewBroadcast"):
            killed = b.get("killed_net_id")
            fallen = turrets.get(int(killed)) if killed is not None else None
            if fallen:
                events.append({"t": t, "type": "building_kill", **fallen,
                               "killer_pid": net_to_pid.get(int(b.get("killer_net_id") or -1)),
                               "pos": None})
            elif killed is not None and int(killed) in ward_units:
                events.append({"t": t, "type": "ward_killed", "ward_type": ward_units[int(killed)],
                               "unit": unit(killed), "killer_pid": net_to_pid.get(int(b.get("killer_net_id") or -1)),
                               "pos": None})
            elif include_non_hero_units:
                events.append({"t": t, "type": "unit_death", "unit": unit(killed),
                               "killer_unit": unit(b.get("killer_net_id")),
                               "broadcast": typ.endswith("Broadcast")})
        elif typ == "SpawnMinion":
            key = (b.get("skin_name") or b.get("name") or "").lower().replace(" ", "")
            ward = next((v for k, v in _WARD_SKINS.items() if k in key), None)
            if ward:
                ward_units[int(b["net_id"])] = ward
                events.append({"t": t, "type": "ward_placed", "ward_type": ward,
                               "unit": unit(b["net_id"]), "pid": None,  # owner not in packet
                               "pos": _pos(b.get("position1"))})
            elif include_non_hero_units:
                events.append({"t": t, "type": "minion_spawn", "unit": unit(b.get("net_id")),
                               "name": b.get("name"), "pos": _pos(b.get("position1"))})
        elif typ == "BarrackSpawnUnit":
            if include_non_hero_units:
                events.append({"t": t, "type": "minion_spawn", "unit": unit(b.get("minion_net_id")),
                               "barrack_unit": unit(b.get("barrack_net_id")),
                               "minion_type": {0: "melee", 0x60: "ranged", 0xC0: "cannon"}.get(b.get("minion_type")),
                               "wave": b.get("wave_count")})
        elif typ == "BuyItem":
            nid = b.get("net_id")
            if is_hero(nid):
                pid = net_to_pid[int(nid)]
                events.append({"t": t, "type": "item_purchase", "pid": pid, "item_id": b.get("item_id"),
                               "slot": b.get("slot"), "item_name": b.get("item_name"),
                               "gold_after": b.get("entity_gold_after_change")})
                state[pid]["gold"] = b.get("entity_gold_after_change")
        elif typ == "RemoveItem":
            nid = b.get("net_id")
            if is_hero(nid):
                # Could be a sale, consumption or combine; packet does not say.
                events.append({"t": t, "type": "item_sell", "pid": net_to_pid[int(nid)],
                               "item_id": None, "slot": b.get("slot"),
                               "gold_after": b.get("entity_gold_after_change"),
                               "ambiguous": True})
        elif typ == "SwapItem":
            nid = b.get("net_id")
            if is_hero(nid):
                events.append({"t": t, "type": "item_swap", "pid": net_to_pid[int(nid)],
                               "from_slot": b.get("source_slot"), "to_slot": b.get("target_slot")})
        elif typ == "UseItem":
            nid = b.get("net_id")
            if is_hero(nid):
                events.append({"t": t, "type": "item_use", "pid": net_to_pid[int(nid)],
                               "slot": b.get("slot"), "item_id": None})
        elif typ in ("Replication", "ReplicationData"):
            for nid, field, value in hero_state(b, net_to_pid):
                pid = net_to_pid[nid]
                state[pid][field] = value
                if not field.startswith("_"):
                    repl_samples.append({"t": t, "pid": pid, field: value})
            unmapped_repl.update(e["name"] for nid, entries in _replication_entries(b) if is_hero(nid)
                                 for e in entries if e.get("name") and e["name"] not in REPLICATION_FIELDS)
        # CreateHero/CreateNeutral/CreateTurret: identities only for now.

    # A champion's timers come as one snapshot a minute. The older set has them
    # for one champion at most and always at zero: blanks, not spells ready to cast.
    if not any(e["type"] == "cooldown_set" and e["cooldown"] for e in events):
        events = [e for e in events if e["type"] != "cooldown_set"]
    doc["events"] = events

    # samples: resampled hero positions + replication snapshots carried forward
    doc["samples"] = _resample(events, heroes, repl_samples, position_hz)

    # Where the recording stops, which need not be where the game did.
    doc["source"]["recorded_until_s"] = timed[-1][0] if timed else None
    doc["source"]["unmapped_replication_names"] = dict(unmapped_repl.most_common(50))

    cov = doc["coverage"]
    seen = {typ for _, typ, _ in timed}
    kept = {e["type"] for e in events}
    whose = {} if include_non_hero_units else {"notes": "only events involving a champion were kept"}

    def cover(channel: str, packet_types: tuple[str, ...], entry: dict) -> None:
        # No packet of the type in the whole match means this file can't show
        # the channel, not that nothing happened.
        cov[channel] = entry if seen & set(packet_types) else {
            "status": "absent", "notes": f"no {' or '.join(packet_types)} packets in this match"}

    if movers_known:
        cov["positions"] = {"status": "sampled", "interval_s": 1.0 / position_hz,
                            "notes": "interpolated from move orders; heroes in enemy fog may be stale"}
        cov["movement_orders"] = {"status": "full", **whose}
    else:
        for ch in ("positions", "movement_orders"):
            cov[ch] = {"status": "absent", "notes": "move packets don't say which unit moved; "
                                                    "casts and attacks still carry exact positions"}
    have = {k for s in repl_samples for k in s}
    for ch, fields in (("health", "hp"), ("mana", "mana"), ("gold", "gold"),
                       ("xp_level", "level"), ("cs", "cs")):
        cov[ch] = ({"status": "partial", "notes": "from Replication packets, on change only"}
                   if fields in have else {"status": "absent", "notes": "no mapped Replication name seen"})
    cover("ability_casts", ("CastSpellAns",), {"status": "full", **whose})
    cover("basic_attacks", ("BasicAttackPos",), {"status": "full", **whose})
    cov["cooldowns"] = ({"status": "sampled", "interval_s": 60.0} if "cooldown_set" in kept else
                        {"status": "absent", "notes": "no timers, but each cast carries its spell's cooldown"})
    cover("damage", ("UnitApplyDamage",), {"status": "full", **whose})
    cover("fog", ("EnterFog", "LeaveFog"), {"status": "full", **whose})
    cover("item_actions", ("BuyItem", "RemoveItem", "SwapItem", "UseItem"),
          {"status": "partial", "notes": "RemoveItem does not say sold vs consumed"})
    cover("kills", ("HeroDie",), {"status": "partial", "notes": "HeroDie has no killer; derive from damage"})
    cov["wards"] = ({"status": "partial", "notes": "owner unknown" if "ward_killed" in kept else
                     "owner unknown, and no ward's end was recorded"} if "ward_placed" in kept
                    else {"status": "absent", "notes": "no SpawnMinion packet matched a known ward"})
    cov["objectives"] = ({"status": "partial", "notes": "turrets only; no monsters or inhibitors yet"} if turrets
                         else {"status": "absent", "notes": "no CreateTurret packets in this match"})
    if include_non_hero_units:
        cov["unit_deaths"] = {"status": "full"}
        cov["minion_spawns"] = {"status": "full"}
    cov["skill_points"] = {"status": "absent", "notes": "level per cast only; no skill-up packet"}
    cov["champion_stats"] = {"status": "absent"}
    return outcome.settle(doc)


def _resample(events: list[dict], heroes: list[dict], repl: list[dict], hz: float) -> list[dict]:
    """Position per hero at `hz`, walking the latest move path at constant speed."""
    if not heroes:
        return []
    end_t = max([e["t"] for e in events] + [s["t"] for s in repl] + [0.0])
    step = 1.0 / hz
    moves: dict[str, list[dict]] = {}
    for e in events:
        if e["type"] == "move":
            moves.setdefault(e["unit"], []).append(e)
    repl_by_pid: dict[int, list[dict]] = {}
    for s in repl:
        repl_by_pid.setdefault(s["pid"], []).append(s)

    out = []
    for h in heroes:
        u = unit_for_pid(h["pid"])
        mv = moves.get(u, [])
        deaths = [e["t"] for e in events if e["type"] == "champion_death" and e["pid"] == h["pid"]]
        rp = repl_by_pid.get(h["pid"], [])
        mi = ri = 0
        cur: dict = {}
        speed = _DEFAULT_MOVE_SPEED
        t = 0.0
        while t <= end_t + 1e-9:
            while mi + 1 < len(mv) and mv[mi + 1]["t"] <= t:
                mi += 1
            while ri < len(rp) and rp[ri]["t"] <= t:
                cur.update({k: v for k, v in rp[ri].items() if k not in ("t", "pid")})
                ri += 1
            pos = None
            if mv and mv[mi]["t"] <= t:
                ordered = mv[mi]["t"]
                # A champion that dies on the way stops there until its next order.
                until = min([t] + [d for d in deaths if d >= ordered])
                pos = _walk(mv[mi]["path"], speed * (until - ordered))
            out.append({"t": round(t, 3), "pid": h["pid"], "pos": pos,
                        "hp": cur.get("hp"), "hp_max": cur.get("hp_max"),
                        "mana": cur.get("mana"), "mana_max": cur.get("mana_max"),
                        "gold": cur.get("gold"), "total_gold": cur.get("total_gold"),
                        "xp": cur.get("xp"), "level": cur.get("level"), "cs": cur.get("cs"),
                        "approx": True})
            t += step
    out.sort(key=lambda s: (s["t"], s["pid"]))
    return out


def _walk(path: list[dict], dist: float) -> dict | None:
    if not path:
        return None
    for a, b in zip(path, path[1:]):
        seg = math.dist((a["x"], a["y"]), (b["x"], b["y"]))
        if dist <= seg and seg > 0:
            f = dist / seg
            return {"x": a["x"] + f * (b["x"] - a["x"]), "y": a["y"] + f * (b["y"] - a["y"])}
        dist -= seg
    return dict(path[-1])


# ---------------------------------------------------------------- inspect

def inspect(matches: Iterable[list[dict]]) -> dict:
    """Report packet shapes and names so the UNVERIFIED mappings can be fixed."""
    shapes, types, fields = Counter(), Counter(), {}
    repl_names, minion_names = Counter(), Counter()
    n = 0
    for packets in matches:
        n += 1
        for raw in packets:
            shapes["packet_type" if "packet_type" in raw else "wrapped" if len(raw) == 1 else "other"] += 1
            typ, b = normalize_packet(raw)
            types[typ] += 1
            fields.setdefault(typ, set()).update(b.keys())
            if typ == "SpawnMinion":
                minion_names[b.get("name")] += 1
            if typ in ("Replication", "ReplicationData"):
                for _, entries in _replication_entries(b):
                    for ent in entries:
                        repl_names[ent.get("name")] += 1
    return {"matches": n, "shapes": dict(shapes), "packet_types": dict(types.most_common()),
            "fields": {k: sorted(v) for k, v in fields.items()},
            "replication_names": dict(repl_names.most_common(80)),
            "spawn_minion_names": dict(minion_names.most_common(40))}


def main(argv=None):
    ap = argparse.ArgumentParser(description="decoded replay packets -> howl match events")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch"); f.add_argument("filename"); f.add_argument("--local-dir")
    i = sub.add_parser("inspect"); i.add_argument("path"); i.add_argument("--max-games", type=int, default=3)
    c = sub.add_parser("convert"); c.add_argument("path"); c.add_argument("-o", "--out-dir", required=True)
    c.add_argument("--max-games", type=int); c.add_argument("--patch")
    c.add_argument("--all-units", action="store_true", help="keep minion/monster/turret events")
    c.add_argument("--hz", type=float, default=1.0)
    a = ap.parse_args(argv)

    if a.cmd == "fetch":
        print(fetch(a.filename, a.local_dir))
    elif a.cmd == "inspect":
        json.dump(inspect(iter_matches(a.path, a.max_games)), sys.stdout, indent=1, default=str)
    else:
        os.makedirs(a.out_dir, exist_ok=True)
        patch = a.patch or os.path.basename(os.path.dirname(os.path.abspath(a.path))) or None
        base = os.path.basename(a.path).split(".")[0]
        bad = skipped = n = 0
        for k, packets in enumerate(iter_matches(a.path, a.max_games)):
            try:
                doc = convert(packets, patch=patch, include_non_hero_units=a.all_units, position_hz=a.hz)
            except ValueError as e:
                skipped += 1
                print(f"match {k}: {e}", file=sys.stderr)
                continue
            doc["source"]["match_id"] = f"{patch}/{base}#{k}"
            errs = validate(doc)
            if errs:
                bad += 1
                print(f"match {k}: {errs[:3]}", file=sys.stderr)
            # Every patch has a batch_001, so the name needs the patch too.
            name = "_".join(filter(None, (patch, base, f"{k:05d}")))
            with gzip.open(os.path.join(a.out_dir, f"{name}.json.gz"), "wt") as out:
                json.dump(doc, out)
            n += 1
        print(f"wrote {n} matches, {bad} with schema errors, skipped {skipped}", file=sys.stderr)


if __name__ == "__main__":
    main()
