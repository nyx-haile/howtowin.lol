"""Fetch a player's own games by Riot ID. For private use on a personal key.

Riot doesn't allow serving other players on a personal or development key, so
nothing here is wired to a web request. It runs by hand and writes to disk.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROUTES = {
    "na1": "americas", "br1": "americas", "la1": "americas", "la2": "americas",
    "kr": "asia", "jp1": "asia",
    "euw1": "europe", "eun1": "europe", "tr1": "europe", "ru": "europe", "me1": "europe",
    "oc1": "sea", "sg2": "sea", "tw2": "sea", "vn2": "sea",
}
RANKED_SOLO = 420
NORMAL_DRAFT = 400    # same rules as ranked; Swiftplay (480) has its own gold and pace
RETRIES = 5
TIERS = ["IRON", "BRONZE", "SILVER", "GOLD", "PLATINUM", "EMERALD", "DIAMOND"]
DRAGON = "https://ddragon.leagueoflegends.com"


class RiotError(RuntimeError):
    pass


class RiotClient:
    def __init__(self, key: str, base: str = "https://{host}.api.riotgames.com"):
        self.key, self.base = key, base

    @classmethod
    def from_env(cls) -> "RiotClient":
        key = os.environ.get("RIOT_API_KEY", "").strip()
        if not key:
            raise SystemExit("set RIOT_API_KEY to your key from developer.riotgames.com")
        return cls(key)

    def get(self, host: str, path: str):
        req = urllib.request.Request(self.base.format(host=host) + path,
                                     headers={"X-Riot-Token": self.key,
                                              # Riot turns away urllib's default name with a 403.
                                              "User-Agent": "match-client/1.0"})
        for attempt in range(RETRIES):
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    return json.load(r)
            except urllib.error.HTTPError as e:
                if e.code == 429 or e.code >= 500:
                    time.sleep(float(e.headers.get("Retry-After") or 2 ** attempt))
                    continue
                hint = {401: "the key is missing or wrong", 403: "the key has expired or lacks access",
                        404: "not found"}.get(e.code, e.reason)
                raise RiotError(f"Riot API {e.code} for {path.split('?')[0]}: {hint}") from None
        raise RiotError(f"Riot API kept refusing {path.split('?')[0]} after {RETRIES} tries")


def player_dir(root: Path, riot_id: str) -> Path:
    return root / re.sub(r"[^\w-]+", "_", riot_id.lower())


def fetch_player(client: RiotClient, riot_id: str, platform: str, count: int, root: Path,
                 queues=(RANKED_SOLO,)) -> Path:
    """Save the player's last `count` games of each queue. Games already on disk are kept."""
    if "#" not in riot_id:
        raise SystemExit('write the Riot ID as "Name#TAG"')
    route = ROUTES.get(platform.lower())
    if route is None:
        raise SystemExit(f"unknown platform {platform!r}; one of {', '.join(ROUTES)}")
    name, tag = (urllib.parse.quote(x, safe="") for x in riot_id.rsplit("#", 1))
    # account-v1 answers from any cluster except sea.
    account = client.get("asia" if route == "sea" else route,
                         f"/riot/account/v1/accounts/by-riot-id/{name}/{tag}")
    out = player_dir(root, riot_id)
    out.mkdir(parents=True, exist_ok=True)
    (out / "player.json").write_text(json.dumps({"puuid": account["puuid"]}))
    ids = [m for q in queues for m in client.get(
        route, f"/lol/match/v5/matches/by-puuid/{account['puuid']}/ids?queue={q}&count={count}")]
    for match_id in ids:
        path = out / f"{match_id}.json"
        if path.exists():
            continue
        game = {"match": client.get(route, f"/lol/match/v5/matches/{match_id}"),
                "timeline": client.get(route, f"/lol/match/v5/matches/{match_id}/timeline")}
        path.write_text(json.dumps(game))
    return out


def crawl(client: RiotClient, platform: str, players_per_tier: int, games_each: int, raw_db: str) -> int:
    """Collect recent ranked games evenly across Iron to Diamond.

    The stored corpus is nearly all Master and above. Safe to stop and rerun:
    games already in the database are not fetched again.
    """
    from raw_db import get_raw_conn, init_raw_db, insert_raw_match

    init_raw_db(raw_db)
    conn, route, saved = get_raw_conn(raw_db), ROUTES[platform.lower()], 0
    for tier in TIERS:
        # One page of one division holds about 200 players; II is mid-tier.
        entries = client.get(platform, f"/lol/league-exp/v4/entries/RANKED_SOLO_5x5/{tier}/II?page=1")
        for entry in entries[:players_per_tier]:
            ids = client.get(route, f"/lol/match/v5/matches/by-puuid/{entry['puuid']}/ids"
                                    f"?queue={RANKED_SOLO}&count={games_each}")
            for match_id in ids:
                if conn.execute("SELECT 1 FROM raw_matches WHERE match_id = ?", (match_id,)).fetchone():
                    continue
                try:
                    match = client.get(route, f"/lol/match/v5/matches/{match_id}")
                    timeline = client.get(route, f"/lol/match/v5/matches/{match_id}/timeline")
                except RiotError as e:
                    print(e)
                    continue
                insert_raw_match(conn, match_id, match, timeline)
                conn.commit()
                saved += 1
        print(f"{tier}: {saved} new games so far", flush=True)
    conn.close()
    return saved


def fetch_items(dragon_dir: Path, version: str | None = None) -> str:
    """Save a patch's item list from Data Dragon (default: current). Needs no key."""
    if version is None:
        with urllib.request.urlopen(f"{DRAGON}/api/versions.json", timeout=30) as r:
            version = json.load(r)[0]
    out = Path(dragon_dir) / version / "item.json"
    if not out.exists():
        with urllib.request.urlopen(f"{DRAGON}/cdn/{version}/data/en_US/item.json", timeout=30) as r:
            body = r.read()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(body)
    return version
