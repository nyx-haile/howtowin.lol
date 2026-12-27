import json
from pathlib import Path

import numpy as np
import pytest

from minute_decisions import rift
from minute_decisions.table import Minutes, add_visits
from minute_decisions.timelines import combine, rows

EX = Path(__file__).resolve().parents[3] / "example"


@pytest.fixture(scope="module")
def game():
    return combine([rows(json.loads((EX / "ex_match").read_text()), json.loads((EX / "ex_timeline").read_text()))])


def test_both_sides_start_in_their_own_fountain(game):
    first = game.row == game.start
    assert game["at_base"][first].all()
    assert (game["zone"][first] == rift.Z["own base"]).all()


def test_lanes_keep_their_names_on_both_sides():
    # Just outside each side's own top outer tower, and in both pits.
    x, y = rift.own_view([981, 4318, 5007, 9866], [10441, 13875, 10471, 4414], np.array([True, False, True, False]))
    assert [rift.ZONES[z] for z in rift.zone(x, y)][:2] == ["top own", "top own"]
    assert [rift.ZONES[z] for z in rift.zone(x, y)][2:] == ["baron pit", "dragon pit"]


def test_totals_match_the_match_record(game):
    info = json.loads((EX / "ex_match").read_text())["info"]
    last = game.row == game.end
    assert game["deaths"][last].sum() == sum(p["deaths"] for p in info["participants"])
    assert game["kills"][last].sum() == sum(p["kills"] for p in info["participants"])


def test_a_visit_after_a_death_is_not_a_recall():
    n = 8
    t = Minutes({
        "player_game": np.zeros(n, int), "minute": np.arange(n), "x": np.full(n, 7000.0), "y": np.full(n, 7000.0),
        "total_gold": np.arange(n) * 400.0 + 500, "deaths": np.array([0, 0, 0, 1, 1, 1, 1, 1]),
        "gold": np.array([500, 0, 400, 0, 0, 400, 0, 400.0]),
    })
    add_visits(t)
    #            shops at 0:xx (start), dies and shops in minutes 3 and 4, recalls in minute 6
    assert t["recall"].tolist() == [False, False, False, False, False, False, True, False]


def test_only_living_players_have_a_decision(game):
    from minute_decisions.families import decision_rows

    r = decision_rows(game)
    assert (game["health"][r] > 0).all()
    assert not game["at_base"][r].any()


def test_a_champion_without_mana_is_never_out_of_it(game):
    riven = game["player_game"] % 10 == 0
    assert (game["mana"][riven] == 1).all()
