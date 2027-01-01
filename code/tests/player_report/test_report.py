import json

import pandas as pd
import pytest

from player_report import benchmark, fake, report
from player_report.extract import deaths, rows

ME = "player-4"


def build(games, ref=None):
    return report.build(games, ME, "GOLD", ref or fake.reference(), "Me")


def test_death_facts_are_read_from_the_events():
    g = fake.game(1, deaths=[(870, 11000, 11000, 2), (950, 2000, 2000, 1)])
    a, b = deaths(g["timeline"]["info"], 4, 7)
    assert (a["enemies"], a["deep"], a["objective"], a["again"]) == (2, True, None, False)
    assert (b["enemies"], b["deep"], b["again"]) == (1, False, True)


def test_objective_only_counts_when_the_enemy_takes_it():
    g = fake.game(1, deaths=[(870, 11000, 11000, 2)])
    dragon = next(e for f in g["timeline"]["info"]["frames"] for e in f["events"] if e["type"] == "ELITE_MONSTER_KILL")
    dragon["killerTeamId"] = 200
    assert deaths(g["timeline"]["info"], 4, 7)[0]["objective"] == "DRAGON"


def test_red_side_half_is_mirrored():
    g = fake.game(1, seat=9, deaths=[(870, 2000, 2000, 1)])
    assert deaths(g["timeline"]["info"], 9, 2)[0]["deep"]


def test_remakes_are_skipped():
    g = fake.game(1)
    g["match"]["info"]["gameDuration"] = 200
    assert rows(g["match"], g["timeline"]) == []


def test_low_farm_is_the_main_finding_with_matching_moments():
    games = [fake.game(n, cs_rate=4.5 if n % 2 else 5.0) for n in range(1, 13)]
    r = build(games)
    assert r["focus"][0]["key"] in ("farm_early", "farm_mid")
    for f in r["focus"]:
        assert f["you"] < f["peers"] and f["cue"] and f["goal"]
        for m in f["moments"]:
            assert str(m["game"]) in r["replays"]
            start, end = m["t"] // 60, m["until"] // 60
            me = [next(p["cs"] for p in fr["p"] if p["id"] == 4) for fr in r["replays"][str(m["game"])]["frames"]]
            assert m["text"].startswith(f"You got {me[end] - me[start]} CS")


def test_an_ordinary_player_is_not_given_a_flaw():
    r = build([fake.game(n, cs_rate=6.8, deaths=[(1000, 7000, 7000, 1)] * 1) for n in range(1, 13)])
    assert r["focus"] == []


def test_too_few_games_is_refused():
    with pytest.raises(ValueError, match="need 5"):
        build([fake.game(n) for n in range(1, 5)])


def test_only_the_chosen_role_and_season_count():
    games = [fake.game(n) for n in range(1, 13)]
    season = games[0]["match"]["info"]["gameVersion"].split(".")[0]
    for g in games[:3]:
        g["match"]["info"]["gameVersion"] = "9.1.1.1"
    r = report.build(games, ME, "GOLD", fake.reference(), "Me", "BOTTOM", season)
    assert r["player"]["games"] == 9 and "9.1" not in r["player"]["patches"]
    with pytest.raises(ValueError, match="only 0 games as top"):
        report.build(games, ME, "GOLD", fake.reference(), "Me", "TOP")


def test_long_games_are_compared_with_long_games():
    """Everyone is dead for longer late on, so that alone is not a habit."""
    d = pd.DataFrame([{"role": "BOTTOM", "champion": "Jinx", "minutes": 40.0, "patch": "15.15", "time_dead": 40 * 0.6 * 9.0}] * 12)
    ref = fake.reference()
    before = report.compare(d, "time_dead", "GOLD", ref)
    ref["habits"]["time_dead"]["BOTTOM"]["length"] = [0.0] * 9 + [3.0, 3.0]
    after = report.compare(d, "time_dead", "GOLD", ref)
    assert before["steps"] < -0.4 and after["steps"] == pytest.approx(0)


def test_far_from_normal_without_a_link_to_rank_is_told_separately():
    ref = fake.reference()
    ref["ladder"]["BOTTOM"]["weights"]["time_dead"] = 0.0
    r = build([fake.game(n, cs_rate=6.8, deaths=[(t, 7000, 7000, 1) for t in range(600, 1700, 120)])
               for n in range(1, 13)], ref)
    assert "time_dead" not in {f["key"] for f in r["focus"]}
    assert [f["key"] for f in r["unusual"]] == ["time_dead"]


def test_each_game_is_compared_with_its_own_season():
    ref = fake.reference()
    newer = json.loads(json.dumps(ref["habits"]))
    newer["time_dead"]["BOTTOM"]["tier"]["GOLD"] = 10
    ref["seasons"] = {"16": {"habits": newer, "curves": {}, "games": 500, "patches": ["16.20"]}}
    d = pd.DataFrame([{"role": "BOTTOM", "champion": "Jinx", "minutes": 30.0, "time_dead": 100.0, "patch": p}
                      for p in ["15.15", "16.20"] * 4])
    c = report.compare(d, "time_dead", "GOLD", ref)
    assert c["normal"].tolist() == [6, 10] * 4


def test_low_farm_with_early_deaths_points_at_the_deaths():
    ref = fake.reference()
    ref["habits"]["lane_deaths"] = {"BOTTOM": ref["habits"]["caught"]["BOTTOM"] | {
        "tier": {"GOLD": 1.5, "PLATINUM": 1.4}, "noise": 1.3, "player_sd": 0.6, "reliability20": 0.8}}
    early = lambda deaths: next(f for f in build([fake.game(n, cs_rate=4.5, deaths=deaths) for n in range(1, 13)],
                                                 ref)["focus"] if f["key"] == "farm_early")
    dying = early([(t, 11000, 2000, 1) for t in (200, 320, 440, 600)])
    assert dying["root"] == {"you": 4.0, "peers": 1.5} and "death" in dying["cue"]
    assert early([])["root"] is None


def test_a_habit_higher_ranks_do_not_share_is_never_stated():
    ref = fake.reference()
    ref["habits"]["pocket"]["BOTTOM"]["tier"] = {"GOLD": 680, "PLATINUM": 700}
    r = build([fake.game(n, hoard=900) for n in range(1, 13)], ref)
    assert "pocket" not in {f["key"] for f in r["focus"]}


def test_normals_count_only_when_asked():
    games = [fake.game(n) for n in range(1, 13)]
    for g in games[:3]:
        g["match"]["info"]["queueId"] = 400
    assert build(games)["player"]["games"] == 9
    both = report.build(games, ME, "GOLD", fake.reference(), "Me", normals=True)["player"]
    assert (both["games"], both["normals"]) == (12, 3)


def test_a_habit_that_does_not_separate_ranks_is_never_stated():
    ref = fake.reference()
    ref["ladder"]["BOTTOM"]["se"]["pocket"] = 1.0
    r = build([fake.game(n, hoard=900) for n in range(1, 13)], ref)
    assert "pocket" not in {f["key"] for f in r["focus"]}


def test_report_holds_no_ids_or_names():
    text = json.dumps(build([fake.game(n, cs_rate=4.5) for n in range(1, 13)]))
    assert "FAKE_" not in text and "stranger" not in text and ME not in text


def test_old_season_is_flagged():
    ref = fake.reference() | {"patches": ["14.3"]}
    assert not build([fake.game(n) for n in range(1, 13)], ref)["evidence"]["same_season"]


def test_suggestions_skip_what_is_no_more_common_than_usual():
    names = {t["champion"] for t in build([fake.game(n) for n in range(1, 13)])["champions"]["try"]}
    assert names == {"Caitlyn", "Ashe"}


def test_benchmark_separates_players_from_luck():
    d = []
    for p in range(80):
        for n in range(10):
            g = fake.game(p * 100 + n, cs_rate=5 + p / 40)
            d += [r | {"player": f"p{p}"} for r in rows(g["match"], g["timeline"], ME)]
    df = pd.DataFrame(d).assign(tier="GOLD", rank=3)
    table, gap = benchmark._fit_role(df, next(h for h in benchmark.HABITS if h.key == "farm_mid"))
    assert benchmark._spread(df, gap)["reliability20"] > 0.9
    shuffled = df.assign(player=df.player.sample(frac=1, random_state=0).to_numpy())
    assert benchmark._spread(shuffled, gap)["reliability20"] < 0.5
