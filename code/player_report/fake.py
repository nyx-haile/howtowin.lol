"""Made-up ranked games in Riot's format, for tests and the site's sample.

Nothing here comes from a real match. Everyone walks between their base and
their lane, farms at a steady rate and dies on a schedule the caller sets.
"""
from __future__ import annotations

import random

ROLES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]
SPOT = {"TOP": (1500, 13000), "JUNGLE": (5200, 8800), "MIDDLE": (7400, 7400),
        "BOTTOM": (13000, 1500), "UTILITY": (12200, 1900)}
CHAMPIONS = ["Garen", "Vi", "Ahri", "Jinx", "Leona", "Darius", "Amumu", "Lux", "Ashe", "Nami"]
CS_RATE = {"TOP": 6.5, "JUNGLE": 6.0, "MIDDLE": 6.7, "BOTTOM": 6.8, "UTILITY": 1.2}


def game(number: int, *, seat: int = 4, minutes: int = 28, cs_rate: float | None = None,
         deaths: list[tuple] = (), hoard: int = 0, champion: str | None = None, won: bool = True) -> dict:
    """`deaths` are (second, x, y, enemies involved) for the player in `seat`."""
    rng = random.Random(number)
    names = list(CHAMPIONS)
    if champion:
        names[seat - 1] = champion
    people = [{"participantId": i, "puuid": f"player-{i}" if i == seat else f"stranger-{number}-{i}",
               "championName": names[i - 1], "teamId": 100 if i <= 5 else 200,
               "teamPosition": ROLES[(i - 1) % 5], "win": (i <= 5) == ((seat <= 5) == won),
               "kills": 4, "assists": 6, "totalTimeSpentDead": 0, "goldEarned": 11000,
               "damageDealtToTurrets": 2000, "totalDamageDealtToChampions": 18000,
               "physicalDamageDealtToChampions": 9000, "magicDamageDealtToChampions": 9000,
               "totalDamageTaken": 20000, "timeCCingOthers": 15} for i in range(1, 11)]
    people[seat - 1]["totalTimeSpentDead"] = 25 * len(deaths)
    events: dict[int, list[dict]] = {m: [] for m in range(minutes + 2)}

    def add(second: float, **e) -> None:
        events[min(int(second // 60) + 1, minutes + 1)].append({"timestamp": int(second * 1000), **e})

    for i in range(1, 11):
        add(5, type="ITEM_PURCHASED", participantId=i, itemId=1055)
        for s in range(240 + 60 * (i % 3), minutes * 60, 330):
            add(s, type="ITEM_PURCHASED", participantId=i, itemId=1036)
        for s in range(100 + 7 * i, minutes * 60, 120 if i % 5 == 0 else 300):
            add(s, type="WARD_PLACED", creatorId=i, wardType="YELLOW_TRINKET")
    foes = [i for i in range(1, 11) if (i <= 5) != (seat <= 5)]
    for second, x, y, enemies in deaths:
        by = rng.sample(foes, max(1, enemies))
        add(second, type="CHAMPION_KILL", killerId=by[0], victimId=seat, assistingParticipantIds=by[1:],
            position={"x": x, "y": y}, bounty=300, shutdownBounty=0)
    add(900, type="ELITE_MONSTER_KILL", killerId=2, killerTeamId=100, monsterType="DRAGON",
        monsterSubType="AIR_DRAGON", position={"x": 9866, "y": 4414})
    frames = []
    for m in range(minutes + 2):
        crowd = {}
        for i, p in enumerate(people, 1):
            x, y = SPOT[p["teamPosition"]]
            if m >= 14:
                x, y = 7400, 7400
            if m < 2:
                x, y = 500, 500
            if i > 5:
                x, y = (14370, 14370) if m < 2 else (x + 700, y + 700)
            rate = cs_rate if i == seat and cs_rate is not None else CS_RATE[p["teamPosition"]]
            cs = max(0, round(rate * (m - 1.5) + rng.uniform(-2, 2))) if m > 1 else 0
            jungle = p["teamPosition"] == "JUNGLE"
            crowd[str(i)] = {
                "participantId": i, "position": {"x": x + rng.randint(-500, 500), "y": y + rng.randint(-500, 500)},
                "minionsKilled": 0 if jungle else cs, "jungleMinionsKilled": cs if jungle else 0,
                "currentGold": 400 + rng.randint(0, 500) + (hoard if i == seat and m > 5 else 0),
                "totalGold": 500 + 380 * m, "xp": 450 * m, "level": min(18, 1 + m * 2 // 3),
                "championStats": {"health": 900 + 40 * m, "healthMax": 1000 + 50 * m, "power": 300, "powerMax": 500},
            }
        frames.append({"timestamp": m * 60_000, "participantFrames": crowd,
                       "events": sorted(events[m], key=lambda e: e["timestamp"])})
    match_id = f"FAKE_{number}"
    return {"match": {"metadata": {"matchId": match_id}, "info": {
                "mapId": 11, "queueId": 420, "gameDuration": (minutes + 1) * 60, "gameVersion": "15.15.1.1",
                "gameStartTimestamp": number * 3_600_000, "participants": people}},
            "timeline": {"metadata": {"matchId": match_id}, "info": {"frames": frames}}}


def reference() -> dict:
    """A small made-up benchmark with round numbers."""
    habits = {"farm_early": (58, 62, 8, 5), "farm_mid": (6.4, 6.8, 1.2, 0.7), "time_dead": (6, 5, 3, 2),
              "pocket": (680, 650, 120, 60), "caught": (0.9, 0.9, 0.9, 0.15)}
    table = {k: {"BOTTOM": {"tier": {"GOLD": a, "PLATINUM": b}, "champion": {"Jinx": 0.0}, "noise": noise,
                            "player_sd": sd, "reliability20": 0.3 if k == "caught" else 0.85, "players": 500}}
             for k, (a, b, noise, sd) in habits.items()}
    curve = [max(0.0, 6.6 * (m - 1.5)) for m in range(1, 31)]
    return {"tiers": ["GOLD", "PLATINUM"], "games": 1000, "patches": ["15.15"], "habits": table,
            "ladder": {"BOTTOM": {"weights": {"farm_early": 0.4, "farm_mid": 0.4, "time_dead": -0.2, "pocket": -0.4},
                                  "se": {k: 0.05 for k in habits}, "r2": 0.6, "players": 500}},
            "curves": {"BOTTOM": {"GOLD": curve, "PLATINUM": [c * 1.05 for c in curve]}},
            "also_play": {"BOTTOM": {"Jinx": {"Ashe": [0.4, 0.3], "Caitlyn": [0.5, 0.35], "Ezreal": [0.3, 0.32]}}}}


def sample() -> dict:
    """The report behind the site's sample page."""
    from .report import build

    rng = random.Random(4)
    games = []
    for n in range(1, 13):
        deaths = [(rng.randint(400, 800), 12500, 2300, 1)]
        deaths += [(s, rng.randint(8000, 11500), rng.randint(8000, 11500), rng.randint(2, 3))
                   for s in sorted(rng.sample(range(900, 1650, 100), rng.randint(3, 5)))]
        games.append(game(n, cs_rate=6.7 + rng.uniform(-0.6, 0.6), deaths=deaths, hoard=rng.randint(40, 420),
                          won=rng.random() < 0.5))
    return build(games, "player-4", "GOLD", reference(), "Sample player") | {"illustrative": True}


if __name__ == "__main__":
    import json
    from pathlib import Path

    out = Path(__file__).resolve().parents[2] / "site/src/lib/report/samples/sample.json"
    out.write_text(json.dumps(sample(), separators=(",", ":")) + "\n")
    print(out)
