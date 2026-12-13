import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from match_events import from_decoded_replay, from_timeline, schema  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", ".."))


def _load(name):
    with open(os.path.join(REPO, "example", name)) as f:
        return json.load(f)


def test_timeline_converts_and_validates():
    doc = from_timeline.convert(_load("ex_timeline"), _load("ex_match"))
    assert schema.validate(doc) == []
    assert len(doc["participants"]) == 10
    assert all(p["champion"] for p in doc["participants"])
    assert doc["coverage"]["ability_casts"]["status"] == "absent"
    assert doc["coverage"]["positions"] == {"status": "sampled", "interval_s": 60.0}
    assert doc["result"]["winning_team"] in (100, 200)
    types = {e["type"] for e in doc["events"]}
    assert {"item_purchase", "champion_kill", "ward_placed", "building_kill"} <= types
    assert len(doc["samples"]) == 10 * len(_load("ex_timeline")["info"]["frames"])


def test_timeline_without_match_json():
    doc = from_timeline.convert(_load("ex_timeline"))
    assert schema.validate(doc) == []
    assert doc["participants"][0]["team_source"] == "pid_convention"


def _synthetic_packets(wrapped):
    flat = [
        {"packet_type": "CreateHero", "time": 0.0, "net_id": 1001, "name": "a", "champion": "Akali"},
        {"packet_type": "CreateHero", "time": 0.0, "net_id": 1002, "name": "b", "champion": "Ezreal"},
        {"packet_type": "WaypointGroup", "time": 1.0, "waypoints": {
            "1001": [{"x": 400, "z": 400}, {"x": 1400, "z": 400}],
            "1002": [{"x": 14300, "z": 14300}]}},
        {"packet_type": "CastSpellAns", "time": 3.0, "caster_net_id": 1001, "spell_name": "AkaliE",
         "slot": 2, "level": 1, "source_position": {"x": 900, "z": 400},
         "target_position": {"x": 1000, "z": 400}, "target_net_ids": [1002],
         "cooldown": 14.5, "mana_cost": 30.0, "windup_time": 0.25},
        {"packet_type": "UnitApplyDamage", "time": 3.3, "source_net_id": 1001, "target_net_id": 1002, "damage": 80.0},
        {"packet_type": "Replication", "time": 3.4, "net_id_to_replication_datas": {
            "1002": [{"name": "health", "data": 500.0}, {"name": "mWeirdThing", "data": 1}]}},
        {"packet_type": "SpawnMinion", "time": 4.0, "net_id": 5000, "name": "JammerDevice",
         "position1": {"x": 7000, "z": 7000}},
        {"packet_type": "LeaveFog", "time": 4.5, "net_id": 1002},
        {"packet_type": "HeroDie", "time": 5.0, "net_id": 1002},
    ]
    if not wrapped:
        return flat
    return [{p["packet_type"]: {k: v for k, v in p.items() if k != "packet_type"}} for p in flat]


def test_decoded_replay_both_encodings():
    for wrapped in (False, True):
        doc = from_decoded_replay.convert(_synthetic_packets(wrapped), patch="12_22")
        assert schema.validate(doc) == [], wrapped
        teams = {p["champion"]: p["team"] for p in doc["participants"]}
        assert teams == {"Akali": 100, "Ezreal": 200}
        types = [e["type"] for e in doc["events"]]
        assert "ability_cast" in types and "damage" in types and "ward_placed" in types
        cast = next(e for e in doc["events"] if e["type"] == "ability_cast")
        assert cast["pid"] == 1 and cast["target_units"] == ["p2"]
        # Akali walks east at default speed: 2s after the order she is ~690 units along.
        s = next(s for s in doc["samples"] if s["pid"] == 1 and s["t"] == 3.0)
        assert 1000 < s["pos"]["x"] < 1200 and s["approx"]
        hp = next(s for s in doc["samples"] if s["pid"] == 2 and s["t"] == 4.0)
        assert hp["hp"] == 500.0
        assert doc["coverage"]["ability_casts"]["status"] == "full"
        assert doc["coverage"]["match_result"]["status"] == "absent"
        assert doc["source"]["unmapped_replication_names"] == {"mWeirdThing": 1}


def test_inspect_reports_shapes():
    rep = from_decoded_replay.inspect([_synthetic_packets(True)])
    assert rep["shapes"] == {"wrapped": 9}
    assert rep["replication_names"]["health"] == 1
