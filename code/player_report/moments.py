"""The exact minutes in a player's games where a habit shows."""
from __future__ import annotations

import numpy as np

from item_jobs.extract import _states
from item_jobs.model import ValueModel, sigmoid

from .extract import deaths
from .words import MONSTER, clock

AFTER_S = 120


class Game:
    """One saved game seen from one player's seat."""

    def __init__(self, saved: dict, puuid: str, value: ValueModel | None):
        self.match, self.info = saved["match"], saved["timeline"]["info"]
        people = self.match["info"]["participants"]
        self.me = next(p for p in people if p["puuid"] == puuid)
        self.pid, self.team = self.me["participantId"], self.me["teamId"]
        self.people = {p["participantId"]: p for p in people}
        rival = [p for p in people if p["teamId"] != self.team and p["teamPosition"] == self.me["teamPosition"]]
        self.rival = rival[0]["participantId"]
        jungler = next(p["participantId"] for p in people
                       if p["teamId"] != self.team and p["teamPosition"] == "JUNGLE")
        self.frames = self.info["frames"]
        self.deaths = deaths(self.info, self.pid, jungler)
        self.shops = sorted({e["timestamp"] / 1000 for f in self.frames for e in f["events"]
                             if e["type"] == "ITEM_PURCHASED" and e.get("participantId") == self.pid})
        self.wards = sorted(e["timestamp"] / 1000 for f in self.frames for e in f["events"]
                            if e["type"] == "WARD_PLACED" and e.get("creatorId") == self.pid
                            and e.get("wardType") != "UNDEFINED")
        self.chance = None
        if value is not None:
            minutes, board = _states(self.info)
            z = value.logit(board, minutes)
            self.chance = sigmoid(z if self.team == 100 else -z)

    def row(self, minute: int, pid: int | None = None) -> dict:
        return self.frames[minute]["participantFrames"][str(pid or self.pid)]

    def cs(self, minute: int, pid: int | None = None) -> int:
        f = self.row(minute, pid)
        return f["minionsKilled"] + f["jungleMinionsKilled"]

    @property
    def last(self) -> int:
        """The last full minute mark."""
        return len(self.frames) - 2

    def swing(self, seconds: float) -> tuple[int, float, int, float] | None:
        """The team's estimated chance at the mark before, and two minutes on."""
        if self.chance is None:
            return None
        a, b = int(seconds // 60), int(seconds // 60) + 1 + AFTER_S // 60
        return (a * 60, float(self.chance[a]), b * 60, float(self.chance[b])) if b <= self.last else None


def _people(n: int) -> str:
    return "nobody else" if n == 0 else "one enemy" if n == 1 else f"{n} enemies"


def death_moments(g: Game, shape: str | None) -> list[dict]:
    out = []
    for i, d in enumerate(g.deaths):
        t = d["t"] / 1000
        after = [k for k in g.deaths if 0 < k["t"] - d["t"] <= 180_000]
        parts = [f"You died to {_people(d['enemies'])}" + (" in the enemy half" if d["deep"] else "")
                 + (f" with {d['gold']:,} gold unspent" if (d["gold"] or 0) >= 800 else "") + "."]
        if d["again"]:
            parts.append(f"Your last death was {round((d['t'] - g.deaths[i - 1]['t']) / 1000)} seconds earlier.")
        if d["objective"]:
            parts.append(f"They took {MONSTER[d['objective']]} within a minute.")
        elif not d["traded"]:
            parts.append("Your team got no kill back.")
        elif after:
            parts.append(f"You died again {round((after[0]['t'] - d['t']) / 1000)} seconds later.")
        swing = g.swing(t)
        cost = swing[1] - swing[3] if swing else 0.0
        fits = {"lane_deaths": t < 840, "deep_deaths": d["deep"] and t >= 840, "again": d["again"],
                "rich_deaths": (d["gold"] or 0) >= 1300}.get(shape or "", True)
        out.append({"t": round(t), "text": " ".join(parts), "score": cost + (0.5 if fits else 0), "swing": swing})
    return out


def farm_moments(g: Game, start: int, end: int, width: int, *, against: bool) -> list[dict]:
    """Stretches where little was farmed. Dead time is left out: that is another habit."""
    out = []
    for a in range(start, min(end, g.last) - width + 1):
        if any(a * 60 - 30 <= d["t"] / 1000 <= (a + width) * 60 for d in g.deaths):
            continue
        mine = g.cs(a + width) - g.cs(a)
        theirs = g.cs(a + width, g.rival) - g.cs(a, g.rival)
        if against and theirs <= mine:
            continue
        champ = g.people[g.rival]["championName"]
        text = f"You got {mine} CS from {a}:00 to {a + width}:00 without dying. "
        text += f"The enemy {{{champ}}} got {theirs}."
        out.append({"t": a * 60, "until": (a + width) * 60, "text": text,
                    "score": (theirs - mine if against else 0) - mine, "swing": None})
    return out


def pocket_moments(g: Game) -> list[dict]:
    out = []
    for m in range(6, g.last + 1):
        gold = g.row(m)["currentGold"]
        t = m * 60
        shop = next((s for s in g.shops if s > t), None)
        dead = next((d["t"] / 1000 for d in g.deaths if d["t"] / 1000 > t), None)
        text = f"You had {gold:,} gold to spend"
        if dead and (shop is None or dead < shop) and dead - t <= 90:
            text += f" and died {round(dead - t)} seconds later, before you shopped."
            gold += 600
        elif shop:
            text += f". You shopped at {clock(shop)}."
        else:
            text += ". You didn't shop again."
        out.append({"t": t, "text": text, "score": gold, "swing": None})
    return out


def gap_moments(g: Game, stamps: list[float], what: str) -> list[dict]:
    edges = [120.0, *[s for s in stamps if s > 120], g.last * 60.0]
    out = []
    for a, b in zip(edges, edges[1:]):
        if b - a >= 180:
            n = sum(a < d["t"] / 1000 <= b for d in g.deaths)
            died = "" if n == 0 else " You died once in that time." if n == 1 else f" You died {n} times in that time."
            out.append({"t": int(a // 60 + 1) * 60, "until": round(b),
                        "text": f"{what} from {clock(a)} to {clock(b)}.{died}",
                        "score": b - a + 60 * n, "swing": None})
    return out


def apart_moments(g: Game) -> list[dict]:
    """Minute marks away from the team while the team was losing people."""
    out = []
    for m in range(15, g.last):
        me = g.row(m)["position"]
        near = sum(1 for i, p in g.people.items() if i != g.pid and p["teamId"] == g.team and
                   np.hypot(g.row(m, i)["position"]["x"] - me["x"], g.row(m, i)["position"]["y"] - me["y"]) < 3000)
        if near >= 2 or any(-45 <= m * 60 - d["t"] / 1000 <= 45 for d in g.deaths):
            continue
        lost = sum(1 for f in g.frames[m:m + 2] for e in f["events"] if e["type"] == "CHAMPION_KILL"
                   and m * 60 <= e["timestamp"] / 1000 <= m * 60 + 60 and e["victimId"] != g.pid
                   and g.people[e["victimId"]]["teamId"] == g.team)
        gained = g.cs(m + 1) - g.cs(m)
        # Staying out of a bad fight, or trading it for something, is not a mistake.
        swing = g.swing(m * 60)
        if lost >= 2 and swing and swing[3] < swing[1] - 0.05:
            out.append({"t": m * 60, "text": f"You were away from your team. In the next minute {lost} teammates "
                        f"died and you got {gained} CS.", "score": lost * 10 - gained, "swing": swing})
    return out


def find(g: Game, habit: str, shape: str | None = None) -> list[dict]:
    if habit == "time_dead":
        return death_moments(g, shape)
    if habit == "farm_early":
        return farm_moments(g, 2, 10, 3, against=True)
    if habit == "farm_mid":
        return farm_moments(g, 14, 25, 3, against=False)
    if habit == "pocket":
        return pocket_moments(g)
    if habit == "wards":
        return gap_moments(g, g.wards, "You placed no wards")
    if habit == "grouped":
        return apart_moments(g)
    if habit == "first_back":
        first = next((s for s in g.shops if s > 120), None)
        if first is None:
            return []
        m = int(first // 60)
        return [{"t": m * 60, "text": f"Your first trip back was at {clock(first)}, with "
                 f"{g.row(m)['currentGold']:,} gold in your pocket.", "score": first, "swing": None}]
    return []


def pick(games: list[Game], habit: str, shape: str | None = None, count: int = 3) -> list[dict]:
    """The clearest moments, one per game."""
    best = []
    for i, g in enumerate(games):
        found = find(g, habit, shape)
        if found:
            best.append(max(found, key=lambda m: m["score"]) | {"game": i})
    best.sort(key=lambda m: -m["score"])
    for m in best:
        del m["score"]
        if m["swing"]:
            m["swing"] = [round(x, 2) for x in m["swing"]]
    return best[:count]
