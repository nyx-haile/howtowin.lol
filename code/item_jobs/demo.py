"""Build the site's two sample item reviews from the game in example/.

The game, the board and the items bought are real. The evidence numbers are
made up by the weights below, and the files are marked illustrative, because
the trained model hasn't passed its checks yet.

    python -m item_jobs.demo
"""
from __future__ import annotations

import json

import numpy as np

from .cli import ROOT
from .extract import CONTEXT, ROLES
from .jobs import JOB_INDEX, JOBS, ItemBook
from .model import C, DRAWS, J, R, Habits, JobModel, ValueModel
from .review import review

OUT = ROOT / "site" / "src" / "lib" / "game" / "samples" / "items"
PLAYERS = {9: "MissFortune", 3: "Akshan"}

_USUAL = {"damage": [3031, 3072, 6673], "pen": [3036], "flatpen": [6676], "antiheal": [3033],
          "armor": [3026], "mr": [3156, 3139]}


def demo_book() -> ItemBook:
    """Data Dragon 14.15.1, cut down to the items in the example game."""
    return ItemBook.load(ROOT / "example" / "ex_items")


def demo_model() -> tuple:
    theta = np.zeros(J + J * C + J * R)

    def on(job, ctx, weight):
        theta[J + JOB_INDEX[job] * C + CONTEXT.index(ctx)] = weight

    on("pen", "enemy_armor", 0.45)
    on("antiheal", "enemy_sustain", 0.5)
    on("armor", "enemy_physical_share", 0.15)
    on("mr", "enemy_physical_share", -0.15)
    theta[JOB_INDEX["damage"]] = 0.05
    noise = np.random.default_rng(0).normal(size=(DRAWS, len(theta))) * 0.05
    mean = dict(enemy_physical_share=0.55, enemy_armor=62, enemy_mr=45, enemy_health=1900,
                enemy_sustain=12, own_armor=60, own_mr=40, ahead=0, minute=17)
    sd = dict(enemy_physical_share=0.15, enemy_armor=16, enemy_mr=8, enemy_health=350,
              enemy_sustain=10, own_armor=20, own_mr=8, ahead=1.2, minute=6)
    counts = np.full((R, 5, J), 0.0)
    for job, n in {"damage": 2400, "pen": 1500, "flatpen": 500, "antiheal": 600, "armor": 300, "mr": 420}.items():
        counts[:, :, JOB_INDEX[job]] = n
    champ = counts[0] / 20
    keys = [f"{c}|{r}" for c in PLAYERS.values() for r in ROLES]
    habits = Habits(counts, {k: champ for k in keys}, {k: _USUAL for k in keys})
    good = {"choice_r2_90": [1, 1], "policy_gain_90": [1, 1]}
    meta = {"at": "purchase", "games": 0, "patches": {"14.15": 1}, "value": {"overall": {"ece": 0.0}}, "choice": good,
            "placebo": {"verdicts": {"clear": 0}, "rated": 1}}
    vec = lambda d: np.array([float(d[k]) for k in CONTEXT])
    value = ValueModel(np.array([0.25, 0.3, 0.1, 0, 0.1, 0.3, 0.1, 0.5, 0.5] + [0.0] * 10))
    return value, JobModel(vec(mean), vec(sd), theta + noise, theta, 0.0), habits, meta


def main() -> None:
    match = json.loads((ROOT / "example" / "ex_match").read_text())
    timeline = json.loads((ROOT / "example" / "ex_timeline").read_text())
    OUT.mkdir(parents=True, exist_ok=True)
    for pid in PLAYERS:
        r = review(match, timeline, pid, demo_book(), demo_model())
        r["illustrative"] = True
        r["replay"]["matchId"] = "sample"  # the real id would lead to its players
        path = OUT / f"{r['replay']['matchId']}-{pid}.json"
        path.write_text(json.dumps(r, separators=(",", ":")) + "\n")
        for m in r["moments"]:
            print(PLAYERS[pid], m["t"], m["item"]["name"], m["job"], m["verdict"], m["best"],
                  {o["job"]: o["effect"] and o["effect"]["effect"] for o in m["options"]}, m["situation"])


if __name__ == "__main__":
    main()
