"""howl match-event schema, version 1.

One JSON document per match, written by any converter in this package
(Riot match-v5 timeline, decoded replay packets, later our own .rofl
decoder). Models read this format only, so they can train on any mix of
sources. Full spec and rationale: docs/match-events-schema.md.

The key rule: an empty list never means "unknown". Each data channel has a
coverage entry saying whether the source can see it at all. A timeline match
has `ability_casts: absent`; its empty cast list means "not observed", not
"never cast". Per-field unknowns inside a record are `null`.

Document shape::

    {
      "schema_version": "howl.match_events/1",
      "source":   {"kind", "dataset", "patch", "match_id", "game_id", "notes"},
      "coverage": {<channel>: {"status", "interval_s"?, "notes"?}},
      "participants": [{"pid", "team", "team_source", "champion", "puuid",
                        "riot_id", "net_id", "role"?, "rank"?}],
      "samples":  [{"t", "pid", <state fields, null when unknown>}],
      "events":   [{"t", "type", ...type fields}],
      "result":   {"winning_team", "duration_s", "source"?}
    }

`result.source` says how we know the winner (see outcome.py). A document has a
winner exactly when coverage says match_result is not `absent`.

Times are seconds since game start (float). Positions are map coordinates
{"x", "y"} in Riot timeline units; replay packets call the second axis `z`
and converters rename it to `y`.
"""

from __future__ import annotations

SCHEMA_VERSION = "howl.match_events/1"

SOURCE_KINDS = ("riot_timeline", "decoded_replay", "rofl")

# Coverage statuses for a channel.
#   full     every occurrence is recorded at source resolution
#   sampled  periodic snapshots only (see interval_s)
#   partial  some occurrences or some fields only (see notes)
#   absent   the source cannot see this channel at all
COVERAGE_STATUSES = ("full", "sampled", "partial", "absent")

# Every channel must appear in coverage. Grouped by what a model needs.
CHANNELS = (
    # state
    "positions",        # samples[].pos
    "health",           # samples[].hp / hp_max
    "mana",             # samples[].mana / mana_max
    "gold",             # samples[].gold / total_gold
    "xp_level",         # samples[].xp / level
    "cs",               # samples[].cs / jungle_cs
    "champion_stats",   # samples[].stats
    # actions
    "movement_orders",  # move events (waypoint paths)
    "ability_casts",    # ability_cast events
    "basic_attacks",    # basic_attack events
    "cooldowns",        # cooldown_set events
    "item_actions",     # item_* events
    "skill_points",     # skill_level_up events
    # outcomes
    "damage",           # damage events
    "kills",            # champion_kill / champion_death events
    "objectives",       # elite_monster_kill / building_kill / turret_plate
    "unit_deaths",      # unit_death events (minions, monsters, wards)
    # vision
    "fog",              # fog_enter / fog_leave events
    "wards",            # ward_placed / ward_killed events
    # meta
    "minion_spawns",    # minion_spawn events
    "match_result",     # result.winning_team
)

# State fields allowed in a sample. All optional; null means unknown.
SAMPLE_FIELDS = (
    "pos", "hp", "hp_max", "mana", "mana_max", "gold", "total_gold",
    "xp", "level", "cs", "jungle_cs", "stats", "approx",
)

# Event type -> required fields (besides "t" and "type"). Optional fields
# may be present and may be null.
EVENT_TYPES: dict[str, tuple[str, ...]] = {
    # actions
    "move":            ("unit", "path"),                 # path: [{x,y}, ...]
    "ability_cast":    ("pid", "slot"),                  # spell_name, level, pos, target_pos, target_units, cooldown, mana_cost, windup
    "basic_attack":    ("unit", "target_unit"),          # pos, target_pos
    "cooldown_set":    ("pid", "slot", "cooldown"),
    "item_purchase":   ("pid", "item_id"),
    "item_sell":       ("pid",),                         # item_id may be null (replay RemoveItem has only slot)
    "item_destroy":    ("pid", "item_id"),
    "item_undo":       ("pid",),
    "item_use":        ("pid",),                         # slot, item_id
    "item_swap":       ("pid", "from_slot", "to_slot"),
    "skill_level_up":  ("pid", "slot"),
    "level_up":        ("pid", "level"),
    # outcomes
    "damage":          ("source_unit", "target_unit", "amount"),
    "champion_kill":   ("victim_pid",),                  # killer_pid, assist_pids, pos, bounty
    "champion_death":  ("pid",),                         # replay HeroDie: no killer known
    # `team` follows Riot: the side that TOOK a monster, but the side that LOST
    # a building or plate.
    "elite_monster_kill": ("monster",),                  # killer_pid, team, pos
    "building_kill":   ("building",),                    # team, lane, killer_pid, pos
    "turret_plate":    ("team", "lane"),
    "unit_death":      ("unit",),                        # killer_unit, unit_kind
    # vision
    "fog_enter":       ("unit",),
    "fog_leave":       ("unit",),
    "ward_placed":     ("ward_type",),                   # pid (owner) may be null, pos, unit
    "ward_killed":     ("ward_type",),                   # killer_pid may be null, pos, unit
    # meta
    "minion_spawn":    ("unit",),                        # lane/barrack, minion_type, wave
    "pause":           (),
    "game_end":        (),
    "other":           ("source_type",),                 # raw: an event we have no type for yet
}

# A `unit` is a string id: "p3" for participant 3, "n1073741859" for a
# replay net id we could not map to a participant.


def unit_for_pid(pid: int) -> str:
    return f"p{pid}"


def unit_for_net_id(net_id: int) -> str:
    return f"n{net_id}"


def empty_coverage(status: str = "absent") -> dict:
    return {ch: {"status": status} for ch in CHANNELS}


def new_document(kind: str, **source) -> dict:
    assert kind in SOURCE_KINDS, kind
    return {
        "schema_version": SCHEMA_VERSION,
        "source": {"kind": kind, "dataset": None, "patch": None,
                   "match_id": None, "game_id": None, "notes": None, **source},
        "coverage": empty_coverage(),
        "participants": [],
        "samples": [],
        "events": [],
        "result": {"winning_team": None, "duration_s": None, "source": None},
    }


def validate(doc: dict) -> list[str]:
    """Return a list of problems; empty means valid. Stdlib only."""
    errs: list[str] = []
    if doc.get("schema_version") != SCHEMA_VERSION:
        errs.append(f"schema_version must be {SCHEMA_VERSION!r}")
    src = doc.get("source") or {}
    if src.get("kind") not in SOURCE_KINDS:
        errs.append(f"source.kind {src.get('kind')!r} not in {SOURCE_KINDS}")

    cov = doc.get("coverage") or {}
    for ch in CHANNELS:
        st = (cov.get(ch) or {}).get("status")
        if st not in COVERAGE_STATUSES:
            errs.append(f"coverage.{ch}.status {st!r} invalid")
        if st == "sampled" and not cov[ch].get("interval_s"):
            errs.append(f"coverage.{ch} sampled but no interval_s")
    for ch in cov:
        if ch not in CHANNELS:
            errs.append(f"coverage has unknown channel {ch!r}")

    winner = (doc.get("result") or {}).get("winning_team")
    if winner not in (100, 200, None):
        errs.append(f"result.winning_team {winner!r} must be 100, 200 or null")
    if (winner is None) != ((cov.get("match_result") or {}).get("status") == "absent"):
        errs.append("coverage.match_result must be absent exactly when there is no winner")

    pids = set()
    for p in doc.get("participants", []):
        if not isinstance(p.get("pid"), int):
            errs.append(f"participant without int pid: {p}")
        pids.add(p.get("pid"))
        if p.get("team") not in (100, 200, None):
            errs.append(f"participant {p.get('pid')} bad team {p.get('team')}")

    for i, s in enumerate(doc.get("samples", [])):
        if not isinstance(s.get("t"), (int, float)) or s.get("pid") not in pids:
            errs.append(f"samples[{i}] needs numeric t and known pid")
        for k in s:
            if k not in ("t", "pid") and k not in SAMPLE_FIELDS:
                errs.append(f"samples[{i}] unknown field {k!r}")
                break

    last_t = float("-inf")
    for i, e in enumerate(doc.get("events", [])):
        et = e.get("type")
        if et not in EVENT_TYPES:
            errs.append(f"events[{i}] unknown type {et!r}")
            continue
        t = e.get("t")
        if not isinstance(t, (int, float)):
            errs.append(f"events[{i}] non-numeric t")
            continue
        if t < last_t:
            errs.append(f"events[{i}] out of order ({t} < {last_t})")
        last_t = t
        for f in EVENT_TYPES[et]:
            if f not in e:
                errs.append(f"events[{i}] ({et}) missing {f!r}")
        if len(errs) > 200:
            errs.append("... truncated")
            break
    return errs
