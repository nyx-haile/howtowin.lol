"""Convert the older decoded-replay set, which says who won, into the schema.

Source: maknee/leaague-of-legends-decoded-replay-packets-s12-unorganized on
Hugging Face (Apache-2.0 on its card, patches 12.10-12.22). One .xz file per
game, named <platform>-<match id>-<date>.xz, some games more than once:

    {"game_info": {...}, "packets": [[packet, ...], ...]}

`game_info` is the result page of the site the replay was recorded from: who
won, and each player's champion, role, rank and account. `packets` are the
packets from_decoded_replay reads, in 30-second blocks, except that these files
have no CreateHero or CreateTurret. Both are rebuilt here, then the rest is
from_decoded_replay's work.

Leave out patches 12.17, 12.18 and 12.22, a third of the games: their clock
stops a few seconds into every block, so `convert` refuses them.

Account names are never copied into the output.

    python -m match_events.from_labelled_replay fetch 12.10/<file>.xz --local-dir DIR
    python -m match_events.from_labelled_replay convert DIR/12.10/*.xz -o out_dir/
"""

from __future__ import annotations

import argparse
import gzip
import json
import lzma
import os
import re
import sys
from itertools import permutations

from . import from_decoded_replay, outcome
from .schema import validate

HF_REPO = "maknee/leaague-of-legends-decoded-replay-packets-s12-unorganized"

# Turrets take the net ids just before the ten champions, always in this order
# (the newer set names them, and their positions match in both).
_TURRETS = (
    "T1_R_03", "T1_R_02", "T1_C_07", "T2_R_03", "T2_R_02", "T2_R_01",
    "T1_C_05", "T1_C_04", "T1_C_03", "T1_C_01", "T1_C_02",
    "T2_C_05", "T2_C_04", "T2_C_03", "T2_C_01", "T2_C_02",
    "OrderTurretShrine", "ChaosTurretShrine",
    "T1_L_03", "T1_L_02", "T1_C_06", "T2_L_03", "T2_L_02", "T2_L_01",
)
_FIRST_TURRET_TO_FIRST_HERO = 25


def read(path: str) -> dict:
    opener = {".xz": lzma.open, ".gz": gzip.open}.get(os.path.splitext(path)[1], open)
    with opener(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def fetch(filename: str, local_dir: str | None = None) -> str:
    """Download one file from the dataset (needs huggingface_hub + network)."""
    from huggingface_hub import hf_hub_download  # noqa: deferred import
    return hf_hub_download(repo_id=HF_REPO, filename=filename,
                           repo_type="dataset", local_dir=local_dir)


def hero_net_ids(packets: list[dict]) -> list[int]:
    """The ten champions: the first ten consecutive net ids that buy items."""
    buyers = sorted({p["BuyItem"]["net_id"] for p in packets if "BuyItem" in p})
    for first, last in zip(buyers, buyers[9:]):
        if last - first == 9:
            return list(range(first, last + 1))
    raise ValueError("can't find ten champions that buy items")


def _match_players(net_ids: list[int], players: list[dict], packets: list[dict]) -> dict[int, dict]:
    """Which of a team's five net ids is which player on the result page.

    Final items against purchases settles it; final gold breaks ties.
    """
    bought: dict[int, set] = {n: set() for n in net_ids}
    gold = dict.fromkeys(net_ids, 0.0)
    for p in packets:
        if "BuyItem" in p and p["BuyItem"]["net_id"] in bought:
            bought[p["BuyItem"]["net_id"]].add(p["BuyItem"]["item_name"])
        elif "Replication" in p:
            for nid, field, value in from_decoded_replay.hero_state(p["Replication"], gold):
                if field == "total_gold":
                    gold[nid] = max(gold[nid], value)

    def page_gold(player: dict) -> float:
        found = re.search(r"([\d.]+)k gold", player.get("cs") or "")
        return float(found[1]) * 1000 if found else 0.0

    def score(order) -> tuple[int, float]:
        pairs = list(zip(net_ids, order))
        return (sum(len(bought[n] & set(pl.get("items") or ())) for n, pl in pairs),
                -sum(abs(gold[n] - page_gold(pl)) for n, pl in pairs))

    return dict(zip(net_ids, max(permutations(players), key=score)))


def convert(match: dict, *, patch: str | None = None, match_id: str | None = None, **options) -> dict:
    """One file to one schema document, winner included."""
    info = match["game_info"]
    packets = [packet for block in match["packets"] for packet in block]
    net_ids = hero_net_ids(packets)

    players: dict[int, dict] = {}
    for side, ids in (("blue", net_ids[:5]), ("red", net_ids[5:])):
        team = [{"role": role, **p} for role, p in (info.get(side) or {}).items()]
        if len(team) != 5:
            raise ValueError(f"result page lists {len(team)} {side} players")
        players.update(_match_players(ids, team, packets))

    first_turret = net_ids[0] - _FIRST_TURRET_TO_FIRST_HERO
    spawned = [{"CreateTurret": {"time": 0.0, "net_id": first_turret + i, "name": f"Turret_{name}_A"}}
               for i, name in enumerate(_TURRETS)]
    spawned += [{"CreateHero": {"time": 0.0, "net_id": n, "champion": players[n].get("champion")}}
                for n in net_ids]

    doc = from_decoded_replay.convert(spawned + packets, patch=patch, **options)
    doc["source"].update(dataset=HF_REPO, match_id=match_id)
    for p in doc["participants"]:
        p["role"], p["rank"] = players[p["net_id"]]["role"], players[p["net_id"]].get("tier")
    doc["result"]["duration_s"] = info.get("game_duration_seconds")
    return outcome.settle(doc, info)


def main(argv=None):
    ap = argparse.ArgumentParser(description="older decoded replays, with winners -> howl match events")
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("fetch"); f.add_argument("filename"); f.add_argument("--local-dir")
    c = sub.add_parser("convert"); c.add_argument("paths", nargs="+"); c.add_argument("-o", "--out-dir", required=True)
    c.add_argument("--hz", type=float, default=1.0)
    a = ap.parse_args(argv)
    if a.cmd == "fetch":
        print(fetch(a.filename, a.local_dir))
        return

    os.makedirs(a.out_dir, exist_ok=True)
    counts = {"written": 0, "repeats": 0, "skipped": 0, "no winner": 0}
    done = set()
    for path in a.paths:
        # <platform>-<match id>-<month>-<day>-<year>.xz; the set repeats some
        # games under another date, and those must not count twice.
        platform, game = os.path.basename(path).split("-")[:2]
        match_id = f"{platform}_{game}"
        if match_id in done:
            counts["repeats"] += 1
            continue
        found = re.search(r"\b\d\d\.\d+\b", os.path.dirname(os.path.abspath(path)))
        try:
            doc = convert(read(path), patch=found and found[0], match_id=match_id, position_hz=a.hz)
            errs = validate(doc)
        except (ValueError, KeyError, EOFError, lzma.LZMAError) as e:
            errs = [f"{type(e).__name__}: {e}"]
        if errs:
            counts["skipped"] += 1
            print(f"{match_id}: {errs[:3]}", file=sys.stderr)
            continue
        done.add(match_id)
        counts["written"] += 1
        counts["no winner"] += doc["result"]["winning_team"] is None
        with gzip.open(os.path.join(a.out_dir, f"{match_id}.json.gz"), "wt") as out:
            json.dump(doc, out)
    print(", ".join(f"{n} {what}" for what, n in counts.items()), file=sys.stderr)


if __name__ == "__main__":
    main()
