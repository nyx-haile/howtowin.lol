"""How faithfully does minute data record each decision?"""
from __future__ import annotations

import numpy as np

from .families import FIRST, LAST
from .rift import ZONES
from .table import ROLES, Minutes


def recall_audit(t: Minutes) -> dict:
    """Share of recalls that leave no trace.

    A recall shows up when gold is spent, or when a minute mark happens to land
    while the player stands in the fountain. The second kind is a random spot
    check, so the share of spot-checked visits without a purchase tells how many
    unseen visits there are. Visits with shopping last a little longer and are
    checked a little more often, so the true share is somewhat higher.
    """
    nxt = t.ahead(1)
    fair = (~t["after_death"] & ~t["at_base"][t.back(1)] & (t.row != t.start) & (nxt != t.row))
    out = {}
    for lo, hi in ((3, 8), (8, 14), (14, 20), (20, 26), (26, 32), (FIRST, LAST)):
        q = fair & (t["minute"] >= lo) & (t["minute"] < hi)
        seen = t["came"] & q
        if seen.sum() < 30:
            continue
        buys = (t["bought"] | t["bought"][nxt])[seen].mean()
        lands = t["came"][q & t["bought"]].mean()
        out[f"{lo}-{hi} min"] = {"spot_checks": int(seen.sum()), "bought_something": float(buys),
                                 "leaves_no_trace": float((1 - buys) * (1 - lands))}
    return out


def zone_audit(t: Minutes) -> dict:
    """How much of a minute one position per minute captures."""
    n1, n2, z = t.ahead(1), t.ahead(2), t["zone"]
    s = ((t["minute"] >= 5) & (t["minute"] <= 25) & (n2 > n1) & (n1 > t.row)
         & ~t["after_death"] & ~t["died"][n1] & ~t["died"][n2] & ~t["at_base"])
    moved = np.hypot(t["x"][n1] - t["x"], t["y"][n1] - t["y"])
    return {
        "same_zone_next_mark": float((z[n1] == z)[s].mean()),
        "same_zone_by_role": {r: float((z[n1] == z)[s & (t["role"] == i)].mean()) for i, r in enumerate(ROLES)},
        "median_distance_between_marks": float(np.median(moved[s])),
        # Hide a mark and guess it from both neighbours.
        "hidden_mark_matches_a_neighbour": float(((z[n1] == z) | (z[n1] == z[n2]))[s].mean()),
        "most_common_zone": float(np.bincount(z[n1][s], minlength=len(ZONES)).max() / s.sum()),
    }
