"""Convert decoded replay packets into the howl match-event schema.

Target: the public dataset maknee/league-of-legends-decoded-replay-packets
(Hugging Face, Apache-2.0, patches 12.22-13.03, ~108 GB). Files are
`<patch>/batch_NNN.jsonl.gz`; each line is one match: {"events": [packet, ...]}.
Packet field names follow the dataset's packets.py.

Hugging Face is blocked from the cloud containers, so run this on
himalayas. It has NOT been run against real files yet: every mapping that
was guessed is marked UNVERIFIED and `--inspect` exists to check them.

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
import sys
from collections import Counter
from typing import Iterable, Iterator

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

# Replication variable name -> sample field. UNVERIFIED: only "health" is
# shown on the dataset card. `inspect` prints every name seen per hero so
# this table can be filled in on real data.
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

# Ward minions are spawned via SpawnMinion. UNVERIFIED names.
_WARD_NAMES = {
    "jammerdevice": "control",
    "sightward": "stealth",
    "yellowtrinket": "stealth_trinket",
    "bluetrinket": "farsight",
    "perkszombieward": "zombie",
}

# Fountain corners in map units, for inferring a hero's team from where it
# first appears (CreateHero carries no team). Blue = 100 bottom-left.
_BLUE_FOUNTAIN = (400.0, 420.0)
_RED_FOUNTAIN = (14340.0, 14390.0)
_DEFAULT_MOVE_SPEED = 345.0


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
    norm = [normalize_packet(p) for p in packets]
    norm.sort(key=lambda tp: float(tp[1].get("time", 0.0)))

    # pass 1: identities
    net_to_pid: dict[int, int] = {}
    heroes: list[dict] = []
    first_pos: dict[int, dict] = {}
    ward_units: dict[int, str] = {}
    for typ, b in norm:
        if typ == "CreateHero":
            nid = int(b["net_id"])
            if nid not in net_to_pid:
                pid = len(heroes) + 1
                net_to_pid[nid] = pid
                heroes.append({"pid": pid, "team": None, "team_source": None,
                               "champion": b.get("champion"), "puuid": None,
                               "riot_id": b.get("name"), "net_id": nid})
        elif typ in ("WaypointGroup", "WaypointGroupWithSpeed"):
            for nid_s, path in (b.get("waypoints") or {}).items():
                nid = int(nid_s)
                if nid in net_to_pid and nid not in first_pos and path:
                    first_pos[nid] = _pos(path[0])
    for h in heroes:
        p = first_pos.get(h["net_id"])
        if p:
            db = math.dist((p["x"], p["y"]), _BLUE_FOUNTAIN)
            dr = math.dist((p["x"], p["y"]), _RED_FOUNTAIN)
            h["team"] = 100 if db < dr else 200
            h["team_source"] = "inferred_spawn_position"
    doc["participants"] = heroes

    def unit(nid) -> str | None:
        if nid is None:
            return None
        nid = int(nid)
        return unit_for_pid(net_to_pid[nid]) if nid in net_to_pid else unit_for_net_id(nid)

    def is_hero(nid) -> bool:
        return nid is not None and int(nid) in net_to_pid

    # pass 2: events
    events: list[dict] = []
    state: dict[int, dict] = {h["pid"]: {} for h in heroes}
    repl_samples: list[dict] = []
    unmapped_repl: Counter = Counter()
    for typ, b in norm:
        t = float(b.get("time", 0.0))
        if typ in ("WaypointGroup", "WaypointGroupWithSpeed"):
            for nid_s, path in (b.get("waypoints") or {}).items():
                if include_non_hero_units or is_hero(nid_s):
                    events.append({"t": t, "type": "move", "unit": unit(nid_s),
                                   "path": [_pos(p) for p in path],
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
            if killed is not None and int(killed) in ward_units:
                events.append({"t": t, "type": "ward_killed", "ward_type": ward_units[int(killed)],
                               "unit": unit(killed), "killer_pid": net_to_pid.get(int(b.get("killer_net_id") or -1)),
                               "pos": None})
            elif include_non_hero_units:
                events.append({"t": t, "type": "unit_death", "unit": unit(killed),
                               "killer_unit": unit(b.get("killer_net_id")),
                               "broadcast": typ.endswith("Broadcast")})
        elif typ == "SpawnMinion":
            key = (b.get("name") or b.get("skin_name") or "").lower().replace(" ", "")
            ward = next((v for k, v in _WARD_NAMES.items() if k in key), None)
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
            for nid, entries in _replication_entries(b):
                if not is_hero(nid):
                    continue
                pid = net_to_pid[nid]
                changed = {}
                for ent in entries:
                    name, val = ent.get("name"), _replication_value(ent.get("data"))
                    field = REPLICATION_FIELDS.get(name)
                    if field is None:
                        unmapped_repl[name] += 1
                    elif val is not None:
                        changed[field] = val
                if changed:
                    state[pid].update(changed)
                    repl_samples.append({"t": t, "pid": pid, **{k: v for k, v in changed.items()
                                                                 if not k.startswith("_")}})
        # CreateHero/CreateNeutral/CreateTurret: identities only for now.

    events.sort(key=lambda e: e["t"])
    doc["events"] = events

    # samples: resampled hero positions + replication snapshots carried forward
    doc["samples"] = _resample(events, heroes, repl_samples, position_hz)

    duration = max((float(b.get("time", 0)) for _, b in norm), default=None)
    doc["result"] = {"winning_team": None, "duration_s": duration}
    doc["source"]["unmapped_replication_names"] = dict(unmapped_repl.most_common(50))

    cov = doc["coverage"]
    seen = {typ for typ, _ in norm}
    whose = {} if include_non_hero_units else {"notes": "only events involving a champion were kept"}

    def cover(channel: str, packet_types: tuple[str, ...], entry: dict) -> None:
        # No packet of the type in the whole match means this file can't show
        # the channel, not that nothing happened.
        cov[channel] = entry if seen & set(packet_types) else {
            "status": "absent", "notes": f"no {' or '.join(packet_types)} packets in this match"}

    orders = ("WaypointGroup", "WaypointGroupWithSpeed")
    cover("positions", orders, {"status": "sampled", "interval_s": 1.0 / position_hz,
                                "notes": "interpolated from move orders; heroes in enemy fog may be stale"})
    have = {k for s in repl_samples for k in s}
    for ch, fields in (("health", "hp"), ("mana", "mana"), ("gold", "gold"),
                       ("xp_level", "level"), ("cs", "cs")):
        cov[ch] = ({"status": "partial", "notes": "from Replication packets on change; UNVERIFIED names"}
                   if fields in have else {"status": "absent", "notes": "no mapped Replication name seen"})
    cover("movement_orders", orders, {"status": "full", **whose})
    cover("ability_casts", ("CastSpellAns",), {"status": "full", **whose})
    cover("basic_attacks", ("BasicAttackPos",), {"status": "full", **whose})
    cover("cooldowns", ("DoSetCooldown",), {"status": "full"})
    cover("damage", ("UnitApplyDamage",), {"status": "full", **whose})
    cover("fog", ("EnterFog", "LeaveFog"), {"status": "full", **whose})
    cover("item_actions", ("BuyItem", "RemoveItem", "SwapItem", "UseItem"),
          {"status": "partial", "notes": "RemoveItem does not say sold vs consumed"})
    cover("kills", ("HeroDie",), {"status": "partial", "notes": "HeroDie has no killer; derive from damage"})
    cov["wards"] = ({"status": "partial", "notes": "owner unknown; ward names UNVERIFIED"} if ward_units
                    else {"status": "absent", "notes": "no SpawnMinion name matched a known ward"})
    cov["objectives"] = {"status": "absent", "notes": "derivable from unit_death of neutral/turret units (TODO)"}
    if include_non_hero_units:
        cov["unit_deaths"] = {"status": "full"}
        cov["minion_spawns"] = {"status": "full"}
    cov["skill_points"] = {"status": "absent", "notes": "level per cast only; no skill-up packet"}
    cov["match_result"] = {"status": "absent", "notes": "not in packets; join on Riot match id if known"}
    cov["champion_stats"] = {"status": "absent"}
    return doc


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
        bad = n = 0
        for k, packets in enumerate(iter_matches(a.path, a.max_games)):
            doc = convert(packets, patch=patch, include_non_hero_units=a.all_units, position_hz=a.hz)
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
        print(f"wrote {n} matches, {bad} with schema errors", file=sys.stderr)


if __name__ == "__main__":
    main()
