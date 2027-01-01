"""The habits a report can talk about, and how each is measured.

`value` turns extracted rows into one number per game; `better` is the
direction players higher up the ladder go. Which of these are allowed into a
report is not decided here: benchmark.py measures whether each one repeats
from game to game, and drops those that don't.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

LANERS = ("TOP", "MIDDLE", "BOTTOM")
ALL = ("TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY")


@dataclass(frozen=True)
class Habit:
    key: str
    value: Callable
    better: int                     # +1 more is better, -1 less is better
    roles: tuple = ALL
    where: Callable | None = field(default=None)  # games in which it can be measured


HABITS = [
    Habit("farm_early", lambda r: r.cs10, 1, LANERS + ("JUNGLE",)),
    Habit("farm_mid", lambda r: r.cs_mid / r.mid_minutes.clip(lower=1), 1, LANERS + ("JUNGLE",),
          lambda r: r.mid_minutes >= 6),
    Habit("lane_deaths", lambda r: r.lane_deaths, -1),
    Habit("ganked", lambda r: r.ganked, -1, LANERS + ("UTILITY",)),
    Habit("caught", lambda r: 10 * r.caught / (r.minutes - 14).clip(lower=1), -1, ALL,
          lambda r: r.minutes >= 20),
    Habit("deep_deaths", lambda r: 10 * r.deep_deaths / (r.minutes - 14).clip(lower=1), -1, ALL,
          lambda r: r.minutes >= 20),
    Habit("again", lambda r: 10 * r.again / r.minutes, -1),
    Habit("objective_deaths", lambda r: 10 * r.objective_deaths / r.minutes, -1),
    Habit("rich_deaths", lambda r: 10 * r.rich_deaths / r.minutes, -1),
    Habit("fights_missed", lambda r: 1 - r.fights_joined / r.fights.clip(lower=1), -1, ALL,
          lambda r: r.fights >= 2),
    Habit("wards", lambda r: 10 * r.wards / r.minutes, 1),
    Habit("wards_cleared", lambda r: 10 * r.wards_cleared / r.minutes, 1),
    Habit("pocket", lambda r: r.pocket, -1),
    Habit("first_back", lambda r: r.first_back / 60, -1),
    Habit("grouped", lambda r: r.marks_grouped / r.marks.clip(lower=1), 1, ALL, lambda r: r.marks >= 6),
    Habit("time_dead", lambda r: r.time_dead / r.minutes / 0.6, -1),
    Habit("control_wards", lambda r: 10 * r.control_wards / r.minutes, 1),
]
BY_KEY = {h.key: h for h in HABITS}
