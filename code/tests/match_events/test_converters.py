import gzip
import json
import lzma
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

from match_events import (from_decoded_replay, from_labelled_replay, from_timeline, outcome,  # noqa: E402
                          schema)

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


HEROES = range(1073741854, 1073741864)  # ten in a row: blue's five, then red's
AKALI, EZREAL = HEROES[0], HEROES[5]
BLUE_NEXUS_TURRET, RED_NEXUS_TURRET, RED_OUTER_TURRET = 1073741838, 1073741843, 1073741832


def _synthetic_packets(wrapped):
    champions = ["Akali", "Vi", "Ahri", "Jinx", "Lulu", "Ezreal", "Sett", "Zed", "Ashe", "Nami"]
    flat = [
        # Red first: the ids decide the sides, not the order in the file.
        *({"packet_type": "CreateHero", "time": 0.0, "net_id": n, "name": f"player {n}", "champion": c}
          for n, c in reversed(list(zip(HEROES, champions)))),
        {"packet_type": "WaypointGroup", "time": 1.0, "waypoints": {  # measured from the map's centre
            str(AKALI): [{"x": -6959, "z": -7012}, {"x": -5959, "z": -7012}],
            str(EZREAL): [{"x": 6941, "z": 6888}]}},
        {"packet_type": "CastSpellAns", "time": 3.0, "caster_net_id": AKALI, "spell_name": "AkaliE",
         "slot": 2, "level": 1, "source_position": {"x": 900, "z": 400},
         "target_position": {"x": 1000, "z": 400}, "target_net_ids": [EZREAL],
         "cooldown": 14.5, "mana_cost": 30.0, "windup_time": 0.25},
        {"packet_type": "UnitApplyDamage", "time": 3.3, "source_net_id": AKALI, "target_net_id": EZREAL, "damage": 80.0},
        {"packet_type": "Replication", "time": 3.4, "net_id_to_replication_datas": {
            str(EZREAL): [{"name": "health", "data": 500.0}, {"name": "mWeirdThing", "data": 1}]}},
        {"packet_type": "SpawnMinion", "time": 4.0, "net_id": 5000, "name": "SightWard", "skin_name": "BlueTrinket",
         "position1": {"x": 7000, "z": 7000}},
        {"packet_type": "LeaveFog", "time": 4.5, "net_id": EZREAL},
        {"packet_type": "HeroDie", "time": 5.0, "net_id": EZREAL},
    ]
    if not wrapped:
        return flat
    return [{p["packet_type"]: {k: v for k, v in p.items() if k != "packet_type"}} for p in flat]


def test_decoded_replay_both_encodings():
    for wrapped in (False, True):
        doc = from_decoded_replay.convert(_synthetic_packets(wrapped), patch="12_22")
        assert schema.validate(doc) == [], wrapped
        teams = {p["champion"]: p["team"] for p in doc["participants"]}
        assert (teams["Akali"], teams["Lulu"], teams["Ezreal"], teams["Nami"]) == (100, 100, 200, 200)
        assert "player" not in json.dumps(doc)  # no player names in the output
        types = [e["type"] for e in doc["events"]]
        assert "ability_cast" in types and "damage" in types
        assert [e["ward_type"] for e in doc["events"] if e["type"] == "ward_placed"] == ["farsight"]
        cast = next(e for e in doc["events"] if e["type"] == "ability_cast")
        assert cast["pid"] == 1 and cast["target_units"] == ["p6"]
        # Akali walks east at default speed: 2s after the order she is ~690 units along.
        s = next(s for s in doc["samples"] if s["pid"] == 1 and s["t"] == 3.0)
        assert 1000 < s["pos"]["x"] < 1200 and s["approx"]
        hp = next(s for s in doc["samples"] if s["pid"] == 6 and s["t"] == 4.0)
        assert hp["hp"] == 500.0
        assert doc["coverage"]["ability_casts"]["status"] == "full"
        assert doc["coverage"]["match_result"]["status"] == "absent"
        assert doc["source"]["unmapped_replication_names"] == {"mWeirdThing": 1}


def _replication(**fields):
    """One packet per field, shaped the way the dataset's own reader expects."""
    return [{"Replication": {"time": 5.0, "net_id_to_replication_datas": {
        str(EZREAL): {"primary_index": 1, "secondary_index": 0, "name": name, "data": data}}}}
        for name, data in fields.items()]


def test_replication_values_are_decoded():
    packets = _synthetic_packets(True) + _replication(
        mHP={"Float": 480.5}, mGold={"Float": 0.0}, mLevelRef={"Int": 3}, mPAR=250.0)
    packets.append({"Replication": {"time": 5.0, "net_id_to_replication_datas": {}}})
    doc = from_decoded_replay.convert(packets)
    s = next(s for s in doc["samples"] if s["pid"] == 6 and s["t"] == 5.0)
    assert (s["hp"], s["gold"], s["level"], s["mana"]) == (480.5, 0.0, 3, 250.0)
    assert from_decoded_replay.inspect([packets])["replication_names"]["mHP"] == 1


def test_blank_state_names_fall_back_to_their_index():
    packets = _synthetic_packets(True) + [{"Replication": {"time": 5.0, "net_id_to_replication_datas": {
        str(EZREAL): {"primary_index": 1, "secondary_index": 1, "name": "", "data": {"Float": 2600.0}}}}}]
    doc = from_decoded_replay.convert(packets)
    assert next(s for s in doc["samples"] if s["pid"] == 6 and s["t"] == 5.0)["total_gold"] == 2600.0


def test_a_cast_without_a_time_takes_its_neighbours():
    packets = _synthetic_packets(False)
    next(p for p in packets if p["packet_type"] == "CastSpellAns")["time"] = 0.0
    events = from_decoded_replay.convert(packets)["events"]
    assert [e["t"] for e in events if e["type"] == "ability_cast"] == [1.0]


def test_a_clock_that_stops_is_refused():
    packets = _synthetic_packets(False) + [{"packet_type": "UseItem", "time": 30.0, "net_id": EZREAL, "slot": 1}]
    with pytest.raises(ValueError, match="clock"):
        from_decoded_replay.convert(packets)


def test_blank_cooldowns_are_absent_not_ready():
    def cooldowns(seconds_left):
        doc = from_decoded_replay.convert(_synthetic_packets(False) + [
            {"packet_type": "DoSetCooldown", "time": 5.0, "net_id": AKALI, "slot": 3,
             "cooldown": seconds_left, "display_cooldown": -1.0}])
        assert schema.validate(doc) == []
        return (doc["coverage"]["cooldowns"]["status"],
                [e["cooldown"] for e in doc["events"] if e["type"] == "cooldown_set"])
    assert cooldowns(42.0) == ("sampled", [42.0])
    assert cooldowns(0.0) == ("absent", [])


def test_moves_without_an_owner_are_absent_not_guessed():
    packets = [p for p in _synthetic_packets(False) if p["packet_type"] != "WaypointGroup"]
    here = {"x": 0, "z": 0}
    # What most patches look like: filed under the path's length, bar a stray id.
    packets += [{"packet_type": "WaypointGroup", "time": t, "waypoints": {key: [here, here]}}
                for t, key in ((1.0, str(AKALI)), (1.5, "2"), (2.0, "2"), (2.5, "2"))]
    doc = from_decoded_replay.convert(packets)
    assert doc["coverage"]["positions"]["status"] == doc["coverage"]["movement_orders"]["status"] == "absent"
    assert not any(e["type"] == "move" for e in doc["events"])
    assert not any(s["pos"] for s in doc["samples"])


def _turret_falls(*net_ids):
    names = {BLUE_NEXUS_TURRET: "Turret_T1_C_01_A", RED_NEXUS_TURRET: "Turret_T2_C_01_A",
             RED_OUTER_TURRET: "Turret_T2_R_03_A"}
    return ([{"CreateTurret": {"time": 0.0, "net_id": n, "owner_net_id": n, "name": name}} for n, name in names.items()]
            + [{"NPCDieMapViewBroadcast": {"time": 6.0, "killer_net_id": AKALI, "killed_net_id": n}} for n in net_ids])


def test_turret_kills_match_the_timeline_wording():
    doc = from_decoded_replay.convert(_synthetic_packets(True) + _turret_falls(RED_OUTER_TURRET))
    assert schema.validate(doc) == []
    kill, = [e for e in doc["events"] if e["type"] == "building_kill"]
    assert (kill["building"], kill["team"], kill["lane"], kill["killer_pid"]) == ("outer_turret", 200, "bot_lane", 1)
    timeline = from_timeline.convert(_load("ex_timeline"))
    known = {(e["building"], e["lane"]) for e in timeline["events"] if e["type"] == "building_kill"}
    assert (kill["building"], kill["lane"]) in known


def test_replay_winner_comes_only_from_a_fallen_nexus_turret():
    def result(*net_ids):
        doc = from_decoded_replay.convert(_synthetic_packets(True) + _turret_falls(*net_ids))
        assert schema.validate(doc) == []
        return doc["result"]["winning_team"], doc["result"]["source"], doc["coverage"]["match_result"]["status"]
    assert result(RED_NEXUS_TURRET) == (100, "ending", "partial")
    assert result(BLUE_NEXUS_TURRET) == (200, "ending", "partial")
    # Ahead is not won, and most of the newer set stops before the end.
    assert result(RED_OUTER_TURRET) == (None, None, "absent")
    assert result(RED_NEXUS_TURRET, BLUE_NEXUS_TURRET) == (None, None, "absent")


def _labelled(blue_win="Victory", red_win="Defeat", falls=()):
    """One game shaped like the older set, a turret and champion id lower than the newer one."""
    first = 1073741853
    items = [f"item {i}" for i in range(10)]
    roles = ["top", "jungle", "mid", "adc", "support"]

    def page(side, order):
        # Listed in another order than the ids: purchases have to sort it out.
        return {roles[i % 5]: {"champion": f"{side}{i}", "account": "Real Name", "tier": "Master",
                               "account_endpoint": "/summoner/Real Name",
                               "cs": f"100 CS - {i + 1}.0k gold", "items": [items[i]]} for i in order}

    buys = [{"BuyItem": {"time": 5.0, "net_id": first + i, "slot": 0, "item_id": 1, "item_name": items[i],
                         "entity_gold_after_change": 0.0}} for i in range(10)]
    minion = [{"BuyItem": {"time": 5.0, "net_id": 1073742109, "slot": 0, "item_id": 2, "item_name": "x"}}]
    late = [{"NPCDieMapViewBroadcast": {"time": t, "killer_net_id": first, "killed_net_id": first - 25 + turret}}
            for turret, t in falls]
    return {"game_info": {"blue_win": blue_win, "red_win": red_win, "game_duration_seconds": 65,
                          "blue": page("blue", [3, 1, 4, 0, 2]), "red": page("red", [9, 8, 7, 6, 5])},
            "packets": [[], [], buys + minion, late]}


def test_labelled_replay_has_winner_rank_and_no_names():
    doc = from_labelled_replay.convert(_labelled(), patch="12.10", match_id="NA1_1")
    assert schema.validate(doc) == []
    assert doc["result"] == {"winning_team": 100, "duration_s": 65, "source": "recorded"}
    assert doc["coverage"]["match_result"] == {"status": "full"}
    assert [(p["champion"], p["team"]) for p in doc["participants"]] == [
        (f"{side}{i}", team) for i, (side, team) in enumerate([("blue", 100)] * 5 + [("red", 200)] * 5)]
    assert doc["participants"][3]["role"] == "adc" and doc["participants"][3]["rank"] == "Master"
    assert "Real Name" not in json.dumps(doc)


def test_sources_that_disagree_leave_the_game_unlabelled():
    doc = from_labelled_replay.convert(_labelled("Defeat", "Victory", falls=[(14, 6.0)]))
    assert schema.validate(doc) == []
    assert doc["result"]["winning_team"] is None
    assert "disagree" in doc["coverage"]["match_result"]["notes"]
    # The page alone can still be asked for.
    info = {"blue_win": "Defeat", "red_win": "Victory"}
    assert outcome.settle(doc, info, sources=("recorded",))["result"]["winning_team"] == 200


def test_labelled_cli_skips_repeats_and_broken_files(tmp_path, capsys):
    folder = tmp_path / "12.10"
    folder.mkdir()
    for name in ("NA1-1-5-31-2022", "NA1-1-6-1-2022", "KR-2-6-1-2022"):
        with lzma.open(folder / f"{name}.xz", "wt") as f:
            json.dump(_labelled(), f)
    (folder / "KR-3-6-1-2022.xz").write_bytes(b"not xz")
    from_labelled_replay.main(["convert", *sorted(map(str, folder.iterdir())), "-o", str(tmp_path / "out")])
    assert sorted(p.name for p in (tmp_path / "out").iterdir()) == ["KR_2.json.gz", "NA1_1.json.gz"]
    assert "2 written, 1 repeats, 1 skipped, 0 no winner" in capsys.readouterr().err
    with gzip.open(tmp_path / "out" / "KR_2.json.gz", "rt") as f:
        assert json.load(f)["source"]["patch"] == "12.10"


def test_schema_rejects_a_winner_the_coverage_denies():
    doc = from_timeline.convert(_load("ex_timeline"), _load("ex_match"))
    doc["coverage"]["match_result"] = {"status": "absent"}
    assert any("match_result" in e for e in schema.validate(doc))


def test_channels_without_packets_are_absent():
    cov = from_decoded_replay.convert(_synthetic_packets(True))["coverage"]
    # The synthetic match has casts and damage, but no cooldown, attack or item packets.
    assert cov["ability_casts"]["status"] == cov["damage"]["status"] == "full"
    assert {cov[c]["status"] for c in ("cooldowns", "basic_attacks", "item_actions")} == {"absent"}


def test_dead_champion_stops_walking():
    packets = _synthetic_packets(False)
    packets.insert(11, {"packet_type": "HeroDie", "time": 2.0, "net_id": AKALI})  # right after the move order
    packets.append({"packet_type": "UseItem", "time": 8.0, "net_id": EZREAL, "slot": 1})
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
    assert rep["shapes"] == {"wrapped": 17}
    assert rep["replication_names"]["health"] == 1
