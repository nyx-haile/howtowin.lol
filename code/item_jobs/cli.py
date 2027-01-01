"""Item-job coaching: train, check, and review a player's games.

    python -m item_jobs.cli items
    python -m item_jobs.cli crawl  --platform na1
    python -m item_jobs.cli train  --raw-db ../data/raw_matches.db --out ../data/item_jobs/model.npz
    python -m item_jobs.cli fetch  --riot-id "Name#TAG" --platform na1 --count 5
    python -m item_jobs.cli review --riot-id "Name#TAG"
"""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
PRIVATE = DATA / "item_jobs"          # git-ignored: models, reports, players' games
REVIEWS = ROOT / "site" / "local-reviews"  # git-ignored, dev server only


def _train(a) -> None:
    from . import evaluate, model
    from .corpus import load_games
    from .extract import HORIZON_MIN

    games, seen = load_games(a.raw_db, a.dragon, patches=a.patches, limit=a.limit, workers=a.workers)
    if len(games) < 100:
        raise SystemExit(f"only {len(games)} usable games of {seen}; need at least 100")
    value, held_out = model.fit_values(games)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "games": len(games), "matches_read": seen,
        "patches": dict(Counter(g.patch for g in games).most_common()),
        "value": evaluate.value_report(games, held_out),
        "at": {},
    }
    for at in HORIZON_MIN:
        t = model.table(games, held_out, at)
        jobs, habits = model.JobModel.fit(t), model.Habits.fit(t)
        report["at"][at] = scores = {
            "decisions": len(t["job"]),
            "job_counts": dict(Counter(model.JOBS[j] for j in t["job"]).most_common()),
            "typical_interval_half_width": evaluate.smallest_visible_gap(jobs, t),
            "penalty": jobs.penalty,
            "choice": evaluate.choice_report(t),
            "placebo": evaluate.placebo(t),
        }
        meta = {"at": at, **{k: report[k] for k in ("games", "patches", "value")},
                **{k: scores[k] for k in ("decisions", "choice", "placebo")}}
        # The purchase model keeps the plain name; review uses it by default.
        path = out if at == "purchase" else out.with_name(f"{out.stem}.{at}{out.suffix}")
        model.save(path, value, jobs, habits, meta)
    out.with_suffix(".report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


def _fetch(a) -> None:
    from .riot import RiotClient, fetch_player

    print(f"saved to {fetch_player(RiotClient.from_env(), a.riot_id, a.platform, a.count, PRIVATE / 'players')}")


def _crawl(a) -> None:
    from .riot import RiotClient, crawl

    n = crawl(RiotClient.from_env(), a.platform, a.players_per_tier, a.games_each, a.raw_db)
    print(f"added {n} games to {a.raw_db}")


def _items(a) -> None:
    from .riot import fetch_items

    for version in a.versions or [None]:
        print(f"item list for {fetch_items(Path(a.dragon), version)} is in {a.dragon}")


def _review(a) -> None:
    from .review import review_player

    n = review_player(PRIVATE / "players", a.riot_id, Path(a.model), Path(a.dragon), REVIEWS)
    print(f"wrote {n} reviews to {REVIEWS}; open /items on the dev server")


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True)

    p = sub.add_parser("train")
    p.add_argument("--raw-db", default=str(DATA / "raw_matches.db"))
    p.add_argument("--dragon", default=str(DATA / "dragon_cache"))
    p.add_argument("--out", default=str(PRIVATE / "model.npz"))
    p.add_argument("--patches", nargs="*", help="keep only these patches, e.g. 16.7")
    p.add_argument("--limit", type=int)
    p.add_argument("--workers", type=int, default=4)
    p.set_defaults(run=_train)

    p = sub.add_parser("fetch")
    p.add_argument("--riot-id", required=True)
    p.add_argument("--platform", default="na1")
    p.add_argument("--count", type=int, default=5)
    p.set_defaults(run=_fetch)

    p = sub.add_parser("review")
    p.add_argument("--riot-id", required=True)
    p.add_argument("--model", default=str(PRIVATE / "model.npz"))
    p.add_argument("--dragon", default=str(DATA / "dragon_cache"))
    p.set_defaults(run=_review)

    p = sub.add_parser("crawl", help="collect rank-balanced games on your own key")
    p.add_argument("--platform", default="na1")
    p.add_argument("--players-per-tier", type=int, default=100)
    p.add_argument("--games-each", type=int, default=10)
    p.add_argument("--raw-db", default=str(DATA / "raw_matches.db"))
    p.set_defaults(run=_crawl)

    p = sub.add_parser("items", help="download item lists (default: current patch)")
    p.add_argument("versions", nargs="*", help="e.g. 16.6.1 16.7.1")
    p.add_argument("--dragon", default=str(DATA / "dragon_cache"))
    p.set_defaults(run=_items)

    a = ap.parse_args(argv)
    a.run(a)


if __name__ == "__main__":
    main()
