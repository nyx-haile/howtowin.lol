"""Get games with your own Riot key. For private use: Riot doesn't allow
serving other players on a personal key, so nothing here answers web requests.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

from item_jobs.riot import RANKED_SOLO, ROUTES, TIERS, RiotClient, fetch_player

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


def crawl(client: RiotClient, platform: str, players_per_tier: int, games_each: int, out: Path,
          days: int = 60, pause: float = 1.25) -> int:
    """Recent games from every rank, one file per player, to refresh the averages.

    Takes one player from each rank in turn, so stopping early still leaves the
    ranks even. Safe to rerun: players already saved are skipped. `pause` keeps
    a personal key under its 100 requests per two minutes.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    def get(host: str, path: str):
        time.sleep(pause)
        return client.get(host, path)

    out.mkdir(parents=True, exist_ok=True)
    route, since, saved = ROUTES[platform.lower()], int(time.time()) - days * 86400, 0
    left = {t: iter(get(platform, f"/lol/league-exp/v4/entries/RANKED_SOLO_5x5/{t}/II?page=1")) for t in TIERS}
    done = Counter(p.name.split("-")[1] for p in out.glob(f"{platform}-*.parquet"))
    for n in range(players_per_tier):
        for tier in TIERS:
            while done[tier] <= n and (entry := next(left[tier], None)):
                path = out / f"{platform}-{tier}-{anon(entry['puuid'])}.parquet"
                if path.exists():
                    continue
                keep = []
                for match_id in get(route, f"/lol/match/v5/matches/by-puuid/{entry['puuid']}/ids"
                                           f"?queue={RANKED_SOLO}&startTime={since}&count={games_each}"):
                    try:
                        keep += rows(get(route, f"/lol/match/v5/matches/{match_id}"),
                                     get(route, f"/lol/match/v5/matches/{match_id}/timeline"))
                    except (KeyError, TypeError, IndexError) as e:
                        print(f"skipped a game: {e}")
                if not keep:
                    continue
                for r in keep:
                    r["player"], r["tier"], r["platform"] = anon(r["player"]), tier, platform.upper()
                pq.write_table(pa.Table.from_pylist(keep), path)
                done[tier] += 1
                saved += len(keep) // 10
        print(f"{n + 1} players per rank, {saved} new games", flush=True)
    return saved
