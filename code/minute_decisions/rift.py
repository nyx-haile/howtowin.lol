"""Summoner's Rift geometry, always seen from the player's own side.

Red players' positions are mirrored over the river, so their base also sits at
the bottom left while top lane stays top and Baron stays Baron.
"""
from __future__ import annotations

import numpy as np

MIRROR = 14860           # x + y along the river; mirrors one fountain onto the other
FOUNTAIN = (400, 460)
FOUNTAIN_RADIUS = 1250   # the shop works within about this distance
ZONES = [
    "top own", "top river", "top enemy", "mid own", "mid river", "mid enemy",
    "bot own", "bot river", "bot enemy",
    "own jungle top", "own jungle bot", "enemy jungle top", "enemy jungle bot",
    "river top", "river bot", "baron pit", "dragon pit", "own base", "enemy base",
]
Z = {name: i for i, name in enumerate(ZONES)}


def own_view(x, y, blue):
    x, y = np.asarray(x, float), np.asarray(y, float)
    return np.where(blue, x, MIRROR - y), np.where(blue, y, MIRROR - x)


def in_fountain(x, y):
    return np.hypot(x - FOUNTAIN[0], y - FOUNTAIN[1]) < FOUNTAIN_RADIUS


def zone(x, y) -> np.ndarray:
    """Index into ZONES for own-view positions."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    depth = x + y - MIRROR                 # below 0 is your half of the map
    river = np.abs(depth) < 1700
    top_side = y > x
    out = np.where(
        river, np.where(top_side, Z["river top"], Z["river bot"]),
        np.where(depth < 0,
                 np.where(top_side, Z["own jungle top"], Z["own jungle bot"]),
                 np.where(top_side, Z["enemy jungle top"], Z["enemy jungle bot"])))
    third = np.where(river, 1, np.where(depth < 0, 0, 2))
    for lane, first in (
        ((x < 2300) | (y > 12600), Z["top own"]),
        ((y < 2300) | (x > 12600), Z["bot own"]),
        (np.abs(x - y) < 1300, Z["mid own"]),
    ):
        out = np.where(lane, first + third, out)
    out = np.where(np.hypot(x - 5007, y - 10471) < 950, Z["baron pit"], out)
    out = np.where(np.hypot(x - 9866, y - 4414) < 950, Z["dragon pit"], out)
    out = np.where(np.hypot(x - 400, y - 460) < 4300, Z["own base"], out)
    return np.where(np.hypot(x - 14400, y - 14460) < 4300, Z["enemy base"], out)
