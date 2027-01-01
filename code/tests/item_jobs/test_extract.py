import json
from pathlib import Path

import numpy as np
import pytest

from item_jobs.corpus import book_for
from item_jobs.extract import STATE_FEATURES, extract, first_parts
from item_jobs.jobs import JOB_INDEX, ItemBook, item_job

EX = Path(__file__).resolve().parents[3] / "example"


def item(name, gold, tags, description="", **extra):
    return {"name": name, "gold": {"total": gold, "purchasable": True}, "tags": tags,
            "description": description, "maps": {"11": True}, **extra}


BOOK = ItemBook({
    "6692": item("Eclipse", 2900, ["Damage"]),
    "3071": item("Black Cleaver", 3000, ["Health", "Damage", "ArmorPenetration"]),
    "3078": item("Trinity Force", 3333, ["Health", "Damage"]),
    "3508": item("Essence Reaver", 2900, ["Damage"]),
    "3009": item("Boots of Swiftness", 1000, ["Boots"]),
}, "14.15.1")


@pytest.fixture(scope="module")
def game():
    return extract(json.loads((EX / "ex_match").read_text()),
                   json.loads((EX / "ex_timeline").read_text()), BOOK)


@pytest.mark.parametrize("tags,text,job", [
    (["Damage", "ArmorPenetration"], "<b>30%</b> Armor Penetration <br> Wounds", "antiheal"),
    (["Armor", "SpellDamage"], "<b>50</b> Armor", "armor"),
    (["SpellBlock", "Health"], "<b>50</b> Magic Resist", "mr"),
    (["Damage", "ArmorPenetration"], "<b>35%</b> Armor Penetration", "pen"),
    (["SpellDamage", "MagicPenetration"], "<b>15</b> Magic Penetration", "flatpen"),
    (["Health", "Damage"], "", "bruiser"),
    (["SpellDamage", "ManaRegen"], "", "support"),
    (["Health", "SpellDamage", "Mana", "ManaRegen"], "", "bruiser"),
])
def test_item_jobs(tags, text, job):
    assert item_job(item("x", 3000, tags, text)) == job


def test_components_and_boots_are_not_decisions():
    assert item_job(item("x", 1300, ["Damage"])) is None
    assert item_job(item("x", 2200, ["Boots"])) is None
    assert item_job(item("x", 3000, ["Damage"], into=["1"])) is None


def test_self_transforming_item_is_completed():
    circlet = item("Circlet", 2250, ["Damage"], into=["2"])
    crown = item("Crown", 2250, ["Damage"])
    assert ItemBook({"1": circlet, "2": crown}, "x").jobs.get(1) is None
    crown["gold"]["purchasable"] = False
    assert ItemBook({"1": circlet, "2": crown}, "x").jobs == {1: "damage"}


def test_game_without_a_version_has_no_item_list():
    assert book_for("", {"14.15": BOOK}) is None
    assert book_for("14.16", {"14.15": BOOK}) is BOOK


def test_undone_purchase_counts_once(game):
    # Gangplank buys Trinity Force, undoes it, and buys it again.
    mine = [d for d in game.decisions if d["champion"] == "Gangplank"]
    assert [d["item"] for d in mine] == [3078]


def test_state_is_the_minute_mark_before_the_purchase(game):
    for d in game.decisions:
        assert 0 <= d["t"] - game.minutes[d["purchase"]["frame"]] * 60 < 61
        assert d["first_part"]["frame"] <= d["purchase"]["frame"]


def test_first_part_is_traced_through_nested_parts():
    part = lambda *made_from: item("x", 300, [], **{"from": [str(i) for i in made_from]})
    book = ItemBook({"1": part(), "2": part(1), "3": part(2, 1), "4": part(1)}, "x")
    # 1 at t=10 goes into 2, then into 3 with the second 1. 4 uses the third 1.
    rows = [(10, 1), (20, 2), (30, 1), (40, 3), (50, 1), (60, 4)]
    assert first_parts(rows, book) == [10, 10, 30, 10, 50, 50]
    assert first_parts([(40, 3)], book) == [40]  # bought whole


def test_slots_count_up_and_sides_are_signed(game):
    riven = [d for d in game.decisions if d["champion"] == "Riven"]
    assert [(d["item"], d["slot"], d["sign"]) for d in riven] == [(6692, 0, 1), (3071, 1, 1)]
    assert riven[0]["job"] == JOB_INDEX["damage"]


def test_final_state_matches_the_result(game):
    assert game.blue_won
    assert game.states[-1, STATE_FEATURES.index("gold")] > 0
    assert np.all(game.states[0] == 0)
