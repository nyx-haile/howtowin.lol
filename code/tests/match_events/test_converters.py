import gzip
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


def test_timeline_result_is_absent_when_nobody_recorded_it():
    timeline = _load("ex_timeline")
    for frame in timeline["info"]["frames"]:
        frame["events"] = [e for e in frame["events"] if e["type"] != "GAME_END"]
    doc = from_timeline.convert(timeline)
    assert doc["result"]["winning_team"] is None
    assert doc["coverage"]["match_result"]["status"] == "absent"
    assert from_timeline.convert(timeline, _load("ex_match"))["coverage"]["match_result"] == {"status": "full"}


def test_timeline_keeps_events_it_has_no_type_for():
    timeline = _load("ex_timeline")
    soul = {"type": "DRAGON_SOUL_GIVEN", "timestamp": 1200500, "teamId": 200, "name": "Ocean"}
    timeline["info"]["frames"][-1]["events"].append(soul)
    doc = from_timeline.convert(timeline)
    assert schema.validate(doc) == []
    assert [e for e in doc["events"] if e["type"] == "other"] == [
        {"t": 1200.5, "type": "other", "source_type": "DRAGON_SOUL_GIVEN", "raw": soul}]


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


def _replication(**fields):
    """One packet per field, shaped the way the dataset's own reader expects."""
    return [{"Replication": {"time": 3.5, "net_id_to_replication_datas": {
        "1002": {"primary_index": 1, "secondary_index": 0, "name": name, "data": data}}}}
        for name, data in fields.items()]


def test_replication_values_are_decoded():
    packets = _synthetic_packets(True) + _replication(
        mHP={"Float": 480.5}, mGold={"Float": 0.0}, mLevelRef={"Int": 3}, mPAR=250.0)
    packets.append({"Replication": {"time": 3.6, "net_id_to_replication_datas": {}}})
    doc = from_decoded_replay.convert(packets)
    s = next(s for s in doc["samples"] if s["pid"] == 2 and s["t"] == 4.0)
    assert (s["hp"], s["gold"], s["level"], s["mana"]) == (480.5, 0.0, 3, 250.0)
    assert from_decoded_replay.inspect([packets])["replication_names"]["mHP"] == 1


def test_channels_without_packets_are_absent():
    cov = from_decoded_replay.convert(_synthetic_packets(True))["coverage"]
    # The synthetic match has casts and damage, but no cooldown, attack or item packets.
    assert cov["ability_casts"]["status"] == cov["damage"]["status"] == "full"
    assert {cov[c]["status"] for c in ("cooldowns", "basic_attacks", "item_actions")} == {"absent"}


def test_dead_champion_stops_walking():
    packets = _synthetic_packets(False)
    packets.append({"packet_type": "HeroDie", "time": 2.0, "net_id": 1001})
    packets.append({"packet_type": "UseItem", "time": 8.0, "net_id": 1002, "slot": 1})
    at = {s["t"]: s["pos"]["x"] for s in from_decoded_replay.convert(packets)["samples"]
          if s["pid"] == 1 and s["pos"]}
    assert at[2.0] == at[3.0] == at[8.0] == 745.0


def test_patches_do_not_overwrite_each_other(tmp_path):
    for patch in ("12_22", "12_23"):
        (tmp_path / patch).mkdir()
        with gzip.open(tmp_path / patch / "batch_001.jsonl.gz", "wt") as f:
            f.write(json.dumps({"events": _synthetic_packets(True)}) + "\n")
        from_decoded_replay.main(["convert", str(tmp_path / patch / "batch_001.jsonl.gz"),
                                  "-o", str(tmp_path / "out")])
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == [
        "12_22_batch_001_00000.json.gz", "12_23_batch_001_00000.json.gz"]


def test_inspect_reports_shapes():
    rep = from_decoded_replay.inspect([_synthetic_packets(True)])
    assert rep["shapes"] == {"wrapped": 9}
    assert rep["replication_names"]["health"] == 1
