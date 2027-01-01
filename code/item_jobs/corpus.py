"""Read raw_matches.db (gzipped match-v5 JSON) without writing to it."""
from __future__ import annotations

import gzip
import json
import sqlite3
from multiprocessing import Pool
from pathlib import Path

from .extract import Game, extract, patch_of
from .jobs import ItemBook

_books: dict[str, ItemBook] = {}


def _init(dragon_dir: str) -> None:
    for path in Path(dragon_dir).glob("*/item.json"):
        _books[patch_of(path.parent.name)] = ItemBook.load(path)


def book_for(patch: str, books: dict[str, ItemBook]) -> ItemBook | None:
    """The patch's own item list, else the nearest one from the same season."""
    if patch in books:
        return books[patch]
    if patch.count(".") != 1:  # aborted games have no version
        return None
    major, minor = (int(x) for x in patch.split("."))
    near = [p for p in books if int(p.split(".")[0]) == major]
    return books[min(near, key=lambda p: abs(int(p.split(".")[1]) - minor))] if near else None


def _parse(row: tuple[bytes, bytes]) -> Game | None:
    match = json.loads(gzip.decompress(row[0]))
    book = book_for(patch_of(match["info"]["gameVersion"]), _books)
    if book is None:
        return None
    try:
        return extract(match, json.loads(gzip.decompress(row[1])), book)
    except (KeyError, StopIteration):  # incomplete record from Riot
        return None


def load_games(raw_db: str, dragon_dir: str, *, patches: list[str] | None = None,
               limit: int | None = None, workers: int = 1) -> tuple[list[Game], int]:
    """Usable games, and how many rows were read."""
    # immutable: the database may sit on a read-only mount, where WAL can't open.
    conn = sqlite3.connect(f"{Path(raw_db).resolve().as_uri()}?mode=ro&immutable=1", uri=True)
    sql = "SELECT match_json, timeline_json FROM raw_matches WHERE timeline_json IS NOT NULL"
    rows = conn.execute(sql + (f" LIMIT {int(limit)}" if limit else ""))
    seen, games = 0, []
    with Pool(workers, _init, (dragon_dir,)) as pool:
        # In batches: a pool reads its whole input ahead, which is gigabytes here.
        while batch := rows.fetchmany(1000):
            seen += len(batch)
            games += [g for g in pool.map(_parse, batch, chunksize=32)
                      if g and (not patches or g.patch in patches)]
            print(f"read {seen} matches, kept {len(games)}", flush=True)
    games.sort(key=lambda g: g.match_id)
    return games, seen
