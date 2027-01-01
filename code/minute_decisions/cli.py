"""Test recall timing and map zone as rated decisions.

    python -m minute_decisions.cli --raw-db ../data/raw_matches.db --out ../data/minute_decisions/report.json
    python -m minute_decisions.cli --public <unzipped Kaggle folder> --out report.json

The report holds totals only: no player, match or account ids.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--raw-db", help="raw_matches.db with match and timeline JSON")
    source.add_argument("--public", help="folder with the public per-minute CSV files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int, help="read at most this many games")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)

    from .report import run
    if a.raw_db:
        from .timelines import load
        t = load(a.raw_db, limit=a.limit, workers=a.workers)
    else:
        from .public_minutes import load
        t = load(a.public, limit=a.limit)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(run(t), indent=1))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
