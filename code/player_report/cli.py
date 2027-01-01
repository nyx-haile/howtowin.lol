"""A player's recent games in, a personal coaching report out.

    python -m player_report.cli corpus                      # public all-ranks set (hours, resumable)
    python -m player_report.cli benchmark                   # what is normal, what repeats, what separates ranks
    python -m player_report.cli crawl   --platform na1      # current games from every rank, on your own key
    python -m player_report.cli refresh                     # add averages from those games
    python -m player_report.cli report  --riot-id "Name#TAG" --platform na1
"""
from __future__ import annotations

import argparse
import json
import urllib.request
from pathlib import Path

from item_jobs.riot import TIERS

ROLES = ["TOP", "JUNGLE", "MIDDLE", "BOTTOM", "UTILITY"]

ROOT = Path(__file__).resolve().parents[2]
PRIVATE = ROOT / "data" / "player_report"     # git-ignored
REPORTS = ROOT / "site" / "local-reports"     # git-ignored, dev server only
TREE = "https://huggingface.co/api/datasets/tryascentgg/lol-matches-15.2/tree/main/data?limit=1000"


def _corpus(a) -> None:
    from .build_corpus import main

    PRIVATE.mkdir(parents=True, exist_ok=True)
    tree = PRIVATE / "tree.json"
    with urllib.request.urlopen(TREE, timeout=60) as r:
        tree.write_bytes(r.read())
    main(str(tree), a.corpus, a.workers)


def _benchmark(a) -> None:
    from . import benchmark, report

    df = benchmark.load(a.corpus)
    ref = benchmark.fit(df) | {"value": benchmark.fit_value(a.corpus)}
    benchmark.save(ref, a.reference)
    checks = {"ladder": {r: {"r2": v["r2"], "players": v["players"]} for r, v in ref["ladder"].items()},
              "findings": report.check_findings(df, ref), "suggestions": benchmark.check_suggestions(df)}
    Path(a.reference).with_suffix(".checks.json").write_text(json.dumps(checks, indent=2))
    print(json.dumps(checks, indent=2))


def _crawl(a) -> None:
    from item_jobs.riot import RiotClient

    from .riot_games import crawl

    print(f"{crawl(RiotClient.from_env(), a.platform, a.players_per_tier, a.games_each, Path(a.recent))} games saved")


def _refresh(a) -> None:
    from . import benchmark

    ref = benchmark.refresh(json.loads(Path(a.reference).read_text()), benchmark.load(a.recent))
    benchmark.save(ref, a.reference)
    for season, s in ref["seasons"].items():
        print(f"season {season}: {s['games']} games, patches {', '.join(s['patches'])}")


def _report(a) -> None:
    from item_jobs.riot import RiotClient, player_dir

    from .report import build
    from .riot_games import fetch

    folder = player_dir(PRIVATE / "players", a.riot_id)
    if not a.offline:
        folder = fetch(RiotClient.from_env(), a.riot_id, a.platform, a.count, PRIVATE / "players",
                       (420, 400) if a.normals else (420,))
    who = json.loads((folder / "player.json").read_text())
    tier = a.tier or who.get("tier")
    if not tier:
        raise SystemExit("this player has no solo queue rank; choose one to compare with, e.g. --tier GOLD")
    saved = [json.loads(p.read_text()) for p in sorted(folder.glob("*_*.json"))]
    try:
        r = build(saved, who["puuid"], tier.upper(), json.loads(Path(a.reference).read_text()), a.riot_id,
                  a.role, a.season, a.normals)
    except ValueError as e:
        raise SystemExit(f"no report: {e}") from None
    REPORTS.mkdir(parents=True, exist_ok=True)
    name = "-".join(x.lower() for x in (folder.name, a.role, a.season, a.normals and "all") if x)
    (REPORTS / f"{name}.json").write_text(json.dumps(r))
    print(f"open /report/{name} on the dev server")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--corpus", default=str(PRIVATE / "corpus"))
    ap.add_argument("--recent", default=str(PRIVATE / "recent"))
    ap.add_argument("--reference", default=str(PRIVATE / "reference.json"))
    sub = ap.add_subparsers(required=True)
    p = sub.add_parser("corpus", help="download and shrink the public set")
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(run=_corpus)
    sub.add_parser("benchmark").set_defaults(run=_benchmark)
    p = sub.add_parser("crawl", help="recent games from every rank, on your own key")
    p.add_argument("--platform", default="na1")
    p.add_argument("--players-per-tier", type=int, default=40)
    p.add_argument("--games-each", type=int, default=20)
    p.set_defaults(run=_crawl)
    sub.add_parser("refresh", help="add averages from the crawled games").set_defaults(run=_refresh)
    p = sub.add_parser("report", help="fetch one player's games and write their report")
    p.add_argument("--riot-id", required=True)
    p.add_argument("--platform", default="na1")
    p.add_argument("--count", type=int, default=30)
    p.add_argument("--tier", type=str.upper, choices=TIERS + ["MASTER", "GRANDMASTER", "CHALLENGER"],
                   help="compare with this rank instead of the player's own")
    p.add_argument("--role", type=str.upper, choices=ROLES, help="default: the role they play most")
    p.add_argument("--normals", action="store_true", help="count normal draft games too")
    p.add_argument("--season", help='only games from this season, e.g. "15" for patches 15.x')
    p.add_argument("--offline", action="store_true", help="use games already saved")
    p.set_defaults(run=_report)
    a = ap.parse_args(argv)
    a.run(a)


if __name__ == "__main__":
    main()
