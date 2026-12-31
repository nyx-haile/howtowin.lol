"""Get games with your own Riot key. For private use: Riot doesn't allow
serving other players on a personal key, so nothing here answers web requests.
"""
from __future__ import annotations

import json
from pathlib import Path

from item_jobs.riot import RANKED_SOLO, ROUTES, TIERS, RiotClient, RiotError, fetch_player

from .build_corpus import anon
from .extract import rows


def fetch(client: RiotClient, riot_id: str, platform: str, count: int, root: Path,
          queues=(RANKED_SOLO,)) -> Path:
    """Save the player's last games and their current rank."""
    folder = fetch_player(client, riot_id, platform, count, root, queues)
    who = json.loads((folder / "player.json").read_text())
    entries = client.get(platform, f"/lol/league/v4/entries/by-puuid/{who['puuid']}")
    who["tier"] = next((e["tier"] for e in entries if e["queueType"] == "RANKED_SOLO_5x5"), None)
    (folder / "player.json").write_text(json.dumps(who))
    return folder


def crawl(client: RiotClient, platform: str, players_per_tier: int, games_each: int, out: Path) -> int:
    """Recent games from every rank, one file per player, to refresh the averages.

    Safe to stop and rerun: players already saved are skipped.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    out.mkdir(parents=True, exist_ok=True)
    route, saved = ROUTES[platform.lower()], 0
    for tier in TIERS:
        entries = client.get(platform, f"/lol/league-exp/v4/entries/RANKED_SOLO_5x5/{tier}/II?page=1")
        for entry in entries[:players_per_tier]:
            path = out / f"{platform}-{anon(entry['puuid'])}.parquet"
            if path.exists():
                continue
            keep = []
            for match_id in client.get(route, f"/lol/match/v5/matches/by-puuid/{entry['puuid']}/ids"
                                              f"?queue={RANKED_SOLO}&count={games_each}"):
                try:
                    keep += rows(client.get(route, f"/lol/match/v5/matches/{match_id}"),
                                 client.get(route, f"/lol/match/v5/matches/{match_id}/timeline"))
                except (RiotError, KeyError, TypeError, IndexError) as e:
                    print(f"skipped a game: {e}")
            if not keep:
                continue
            for r in keep:
                r["player"], r["tier"], r["platform"] = anon(r["player"]), tier, platform.upper()
            pq.write_table(pa.Table.from_pylist(keep), path)
            saved += len(keep) // 10
        print(f"{tier}: {saved} new games so far", flush=True)
    return saved
