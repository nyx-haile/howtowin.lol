"""Stream the public all-ranks set and keep one small row per player per game.

Set: huggingface.co/datasets/tryascentgg/lol-matches-15.2 (MIT, solo queue,
NA and EUW, all ranks, patches from mid-2025). Player ids are hashed on the
way in and names are never read.
"""
from __future__ import annotations

import hashlib
import json
import random
import subprocess
import sys
import time
from multiprocessing import Pool
from pathlib import Path

from item_jobs.extract import _states

from .extract import rows

REPO = "https://huggingface.co/datasets/tryascentgg/lol-matches-15.2/resolve/main/"


def anon(puuid: str) -> str:
    return hashlib.blake2b(puuid.encode(), digest_size=8).hexdigest()


def one(job: tuple[str, str]) -> str:
    import orjson
    import pyarrow as pa
    import pyarrow.parquet as pq

    path, out_dir = job
    name = Path(path).stem
    done = Path(out_dir) / f"{name}.parquet"
    if done.exists():
        return f"{name} kept"
    keep, states, bad, offset = [], [], 0, 0
    # curl, not urllib: it resumes and honours the environment's proxy.
    raw = Path(out_dir) / f"{name}.part"
    for _ in range(40):
        if subprocess.run(["curl", "-sSfL", "-C", "-", "-o", str(raw), REPO + path]).returncode == 0:
            break
        time.sleep(random.uniform(20, 50))   # the host limits requests per five minutes
    else:
        return f"{name} FAILED"
    with open(raw, "rb") as f:
        for line in f:
            start, offset = offset, offset + len(line)
            try:
                d = orjson.loads(line)
                if not d.get("timeline"):
                    continue
                got = rows(d["match"], d["timeline"])
                for r in got:
                    r["player"] = anon(r["player"])
                    r["tier"], r["platform"] = d["tier"], d["platform"]
                    r["file"], r["offset"], r["length"] = name, start, len(line)
                if got:
                    minutes, board = _states(d["timeline"]["info"])
                    won = got[0]["won"]
                    states += [{"match": got[0]["match"], "tier": d["tier"], "minute": float(m),
                                "blue_won": won, "s": s.tolist()}
                               for m, s in zip(minutes[4::5], board[4::5])]
                keep += got
            except (KeyError, TypeError, IndexError, ValueError, AttributeError):
                bad += 1
    raw.unlink()
    if keep:
        pq.write_table(pa.Table.from_pylist(states), done.with_suffix(".states"))
        pq.write_table(pa.Table.from_pylist(keep), done)
    return f"{name} {len(keep) // 10} games, {bad} unreadable"


def main(tree: str, out_dir: str, workers: int = 4) -> None:
    files = [x["path"] for x in json.load(open(tree)) if x["path"].endswith(".jsonl")]
    random.Random(1).shuffle(files)     # so a partial run still covers every rank
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    with Pool(workers) as pool:
        for i, msg in enumerate(pool.imap_unordered(one, [(f, out_dir) for f in files]), 1):
            print(i, len(files), msg, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:3])
