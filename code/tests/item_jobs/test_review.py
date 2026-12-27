import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import pytest

from item_jobs.demo import demo_book, demo_model
from item_jobs.model import load, save
from item_jobs.review import (carried, compact_replay, patch_is_current, proven, review,
                              review_player)
from item_jobs.riot import RiotClient, RiotError, fetch_player

ROOT = Path(__file__).resolve().parents[3]
MATCH = json.loads((ROOT / "example" / "ex_match").read_text())
TIMELINE = json.loads((ROOT / "example" / "ex_timeline").read_text())
AKSHAN = 3


def rated(trained=None):
    return review(MATCH, TIMELINE, AKSHAN, demo_book(), trained or demo_model())


def test_reviews_each_completed_item_on_a_minute_mark():
    r = rated()
    assert [m["item"]["name"] for m in r["moments"]] == [
        "Infinity Edge", "Immortal Shieldbow", "Mortal Reminder"]
    assert all(m["t"] % 60 == 0 and m["t"] <= m["boughtAt"] for m in r["moments"])
    assert r["moments"][1]["verdict"] == "clear"


def test_unproven_model_makes_no_claims():
    value, jobs, habits, meta = demo_model()
    meta["choice"]["choice_r2_90"] = [-0.001, 0.001]
    assert not proven(meta)
    for m in rated((value, jobs, habits, meta))["moments"]:
        assert m["verdict"] in ("unproven", "thin") and m["best"] is None
        assert all(o["effect"] is None for o in m["options"])


def test_miscalibrated_model_is_not_proven():
    meta = demo_model()[3]
    assert proven(meta)
    meta["value"]["10-15 min"] = {"ece": 0.03}
    assert not proven(meta)


def test_model_from_an_older_patch_makes_no_claims():
    value, jobs, habits, meta = demo_model()
    meta["patches"] = {"14.10": 1}
    assert {m["reason"] for m in rated((value, jobs, habits, meta))["moments"]} == {"patch"}


def test_patch_window_ignores_stray_games():
    assert patch_is_current("16.9", {"16.7": 100, "16.6": 40})
    assert not patch_is_current("16.25", {"16.7": 100, "16.25": 1})
    assert not patch_is_current("17.1", {"16.24": 100})


def test_replay_carries_no_player_identity():
    text = json.dumps(compact_replay(MATCH, TIMELINE))
    for p in MATCH["info"]["participants"]:
        assert p["puuid"] not in text
        assert p["riotIdGameName"] not in text


def test_carried_items_match_the_final_scoreboard():
    book = demo_book()
    # Rune boots, support quest upgrades and a broken armguard are never logged as bought.
    unlogged = {2421, 2422, 3869, 3877}

    def lasting(ids):
        return sorted(i for i in ids if i and i not in unlogged
                      and not {"Trinket", "Consumable"} & set(book.items[i]["tags"]))

    bags = carried(TIMELINE["info"], 10**9)
    for p in MATCH["info"]["participants"]:
        assert lasting(bags[p["participantId"]]) == lasting(p[f"item{k}"] for k in range(6))


def test_scoreboard_shows_the_pause_not_the_purchase():
    second = rated()["moments"][1]
    mine = next(r for r in second["scoreboard"] if r["id"] == AKSHAN)
    names = [i["name"] for i in mine["items"]]
    assert "Infinity Edge" in names and second["item"]["name"] not in names
    assert len(second["scoreboard"]) == 10


def test_scoreboard_follows_a_model_that_asks_at_the_first_part():
    value, jobs, habits, meta = demo_model()
    early = rated((value, jobs, habits, {**meta, "at": "first_part"}))["moments"]
    assert [m["t"] // 60 for m in early] == [3, 9, 16]  # 9, 16 and 19 at the purchase
    mine = next(r for r in early[0]["scoreboard"] if r["id"] == AKSHAN)
    parts = set(demo_book().parts(early[0]["item"]["id"]))
    assert parts and not parts & {i["id"] for i in mine["items"]}


def test_model_survives_saving(tmp_path):
    save(tmp_path / "m.npz", *demo_model())
    assert rated(load(tmp_path / "m.npz")) == rated()


@pytest.fixture
def riot():
    """A stand-in Riot API that rate-limits the first call."""
    me = MATCH["info"]["participants"][AKSHAN - 1]["puuid"]
    calls = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            calls.append(self.path)
            status, body = 200, None
            if self.headers["X-Riot-Token"] != "good":
                status = 403
            elif len(calls) == 1:
                status = 429
            elif "/by-riot-id/" in self.path:
                body = {"puuid": me}
            elif "/ids" in self.path:
                body = [MATCH["metadata"]["matchId"]]
            else:
                body = TIMELINE if self.path.endswith("/timeline") else MATCH
            self.send_response(status)
            if status == 429:
                self.send_header("Retry-After", "0")
            self.end_headers()
            self.wfile.write(json.dumps(body).encode())

        def log_message(self, *a):
            pass

    server = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}", calls
    server.shutdown()


def test_riot_id_to_reviews(riot, tmp_path):
    base, calls = riot
    client = RiotClient("good", base)
    fetch_player(client, "Some Name#NA1", "na1", 5, tmp_path / "players")
    assert calls[1] == "/riot/account/v1/accounts/by-riot-id/Some%20Name/NA1"
    before = len(calls)
    fetch_player(client, "Some Name#NA1", "na1", 5, tmp_path / "players")
    assert len(calls) == before + 2  # the saved game is not fetched again

    save(tmp_path / "m.npz", *demo_model())
    dragon = tmp_path / "dragon" / "14.15.1"
    dragon.mkdir(parents=True)
    (dragon / "item.json").write_text(json.dumps(
        {"version": "14.15.1", "data": {str(k): v for k, v in demo_book().items.items()}}))
    n = review_player(tmp_path / "players", "Some Name#NA1", tmp_path / "m.npz",
                      tmp_path / "dragon", tmp_path / "out")
    assert n == 1
    saved = json.loads(next((tmp_path / "out").glob("*.json")).read_text())
    assert saved["playerId"] == AKSHAN and not saved["illustrative"]


def test_games_saved_with_another_key_are_skipped(tmp_path):
    folder = tmp_path / "players" / "a_b"
    folder.mkdir(parents=True)
    (folder / "player.json").write_text(json.dumps({"puuid": "other"}))
    (folder / "NA1_1.json").write_text(json.dumps({"match": MATCH, "timeline": TIMELINE}))
    save(tmp_path / "m.npz", *demo_model())
    dragon = tmp_path / "dragon" / "14.15.1"
    dragon.mkdir(parents=True)
    (dragon / "item.json").write_text(json.dumps(
        {"data": {str(k): v for k, v in demo_book().items.items()}}))
    assert review_player(tmp_path / "players", "A#B", tmp_path / "m.npz",
                         tmp_path / "dragon", tmp_path / "out") == 0


def test_bad_key_is_explained(riot, tmp_path):
    with pytest.raises(RiotError, match="expired"):
        fetch_player(RiotClient("bad", riot[0]), "A#B", "na1", 1, tmp_path)
