"""Load the public per-minute set used for the first test.

Kaggle: nathansmallcalder/league-of-legends-ranked-post-match-and-timeline
(MIT licence, EUW and EUNE, about 97% Master and above). It follows one or two
players per game and has no health, mana, events or other players' positions.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .rift import own_view
from .table import ORNN, ROLES, Minutes, add_visits

OBJECTIVES = ["Kills", "Towers", "Inhibitors", "Dragons", "Barons", "Voidgrubs", "Heralds"]


def load(folder: str | Path, *, limit: int | None = None) -> Minutes:
    import polars as pl

    def read(name):
        d = pl.read_csv(Path(folder) / f"{name}.csv")
        return d.rename({d.columns[0]: d.columns[0].lstrip("\ufeff")})

    games = read("SummonerMatchTbl").join(
        read("MatchStatsTbl").select("SummonerMatchFk", "Lane").unique("SummonerMatchFk"),
        left_on="SummonerMatchId", right_on="SummonerMatchFk")
    games = games.filter(pl.col("Lane").is_in(ROLES) & (pl.col("ChampionFk") != ORNN))
    # The same player in the same game can be stored twice.
    games = games.unique(["SummonerFk", "MatchFk"], keep="first")
    if limit:
        some = games.select("MatchFk").unique().sort("MatchFk").head(limit)
        games = games.join(some, on="MatchFk", how="semi")
    d = read("MatchTimelineTbl").join(
        games, left_on="SummonerMatchFk", right_on="SummonerMatchId").sort("SummonerMatchFk", "Minute")

    def col(name, kind=np.float32):
        return d[name].to_numpy().astype(kind)

    pg = col("SummonerMatchFk", np.int64)
    first = np.r_[True, pg[1:] != pg[:-1]]
    blue = ((col("PositionX") + col("PositionY"))[first] < 14800)[np.cumsum(first) - 1]
    x, y = own_view(col("PositionX"), col("PositionY"), blue)
    _, match = np.unique(d["MatchFk"].to_numpy(), return_inverse=True)
    t = Minutes({
        "player_game": pg, "match": match, "player": col("SummonerFk", np.int64),
        "role": np.array([ROLES.index(r) for r in d["Lane"].to_list()]),
        "champion": np.unique(col("ChampionFk", np.int64), return_inverse=True)[1],
        "minute": col("Minute"), "blue": blue, "won": col("Win") > 0,
        "x": x.astype(np.float32), "y": y.astype(np.float32),
        "total_gold": col("TotalGold"), "gold": col("CurrentGold"), "xp": col("Xp"), "level": col("Level"),
        "cs": col("MinionsKilled") + col("JungleMinionsKilled"),
        "dealt": col("DmgDealtToChampions"), "taken": col("DmgTaken"),
        "kills": col("Kills"), "deaths": col("Deaths"), "assists": col("Assists"),
        "lane_gold": col("GoldDiff"), "lane_xp": col("XpDiff"), "team_gold": col("TeamGoldDiff"),
        **{f"team_{o.lower()}": col(f"Team{o}") for o in OBJECTIVES},
        **{f"enemy_{o.lower()}": col(f"Enemy{o}") for o in OBJECTIVES},
    })
    add_visits(t)
    return t
