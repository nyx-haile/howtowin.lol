"""One row per player per minute mark: the shape every loader produces.

Rows are sorted by player-game, then minute, with no gaps. `start` holds the
row where each player-game begins. Loaders leave a column out when their source
doesn't record it.
"""
from __future__ import annotations

import numpy as np

from .rift import in_fountain, zone

ROLES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]
MIN_SPEND = 50           # the cheapest thing in the shop; smaller moves are rounding
ORNN = 516               # buys away from the shop, so his spending says nothing


class Minutes:
    def __init__(self, cols: dict[str, np.ndarray]):
        self.c = cols
        pg = cols["player_game"]
        first = np.r_[True, pg[1:] != pg[:-1]]
        self.start = np.flatnonzero(first)[np.cumsum(first) - 1]
        self.end = np.r_[np.flatnonzero(first)[1:], len(pg)][np.cumsum(first) - 1] - 1
        self.row = np.arange(len(pg))

    def __getitem__(self, k):
        return self.c[k]

    def __len__(self):
        return len(self.row)

    def ahead(self, k: int) -> np.ndarray:
        """Row k minutes later, or the last minute of the game."""
        return np.minimum(self.row + k, self.end)

    def back(self, k: int) -> np.ndarray:
        return np.maximum(self.row - k, self.start)

    def gained(self, name: str, k: int = 1) -> np.ndarray:
        """Change in a running total over the last k minutes."""
        return (self.c[name] - self.c[name][self.back(k)]).astype(np.float32)


def add_visits(t: Minutes) -> None:
    """Infer base visits. The timeline has no recall event.

    spent:   gold left the player's purse during the minute ending at this row
    at_base: standing in the fountain at this row
    died:    died during the minute ending at this row
    recall:  a visit in the minute ending at this row that no death explains
    """
    prev = t.back(1)
    moved = t.row != prev
    if "spent" not in t.c:
        t.c["spent"] = np.where(
            moved, t["total_gold"] - t["total_gold"][prev] - (t["gold"] - t["gold"][prev]), 0)
    t.c["zone"] = zone(t["x"], t["y"])
    t.c["at_base"] = in_fountain(t["x"], t["y"])
    t.c["died"] = moved & (t["deaths"] > t["deaths"][prev])
    # A death shortly before the minute began can also end in the shop.
    t.c["after_death"] = t["died"] | t["died"][prev]
    t.c["bought"] = moved & (t["spent"] >= MIN_SPEND) & (t["minute"] > 1)
    came = t["at_base"] & ~t["at_base"][prev] & moved & (t["minute"] > 1)
    t.c["recall"] = (t["bought"] | came) & ~t["after_death"] & ~t["at_base"][prev]
    t.c["came"] = came


def minutes_since(t: Minutes, flag: np.ndarray) -> np.ndarray:
    """Minutes since `flag` was last true in this player-game (or since the start)."""
    last = np.maximum.accumulate(np.where(flag | (t.row == t.start), t.row, 0))
    return (t.row - last).astype(np.float32)
