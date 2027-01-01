"""Turn one player's game into the review JSON the site replays."""
from __future__ import annotations

import json
from pathlib import Path

from .corpus import book_for
from .extract import CONTEXT, HORIZON_MIN, extract, patch_of
from .jobs import JOBS, LABELS, ItemBook
from .model import load, rate
from .riot import player_dir

SIDES = {100: "blue", 200: "red"}
MAX_ECE = 0.02     # calibration error, overall and in every five-minute bucket
MAX_PATCH_AGE = 2  # items change; older evidence is shown but never called clear


def proven(meta: dict) -> bool:
    """Did the model pass its own held-out checks? If not, it makes no claims."""
    choice, fake = meta["choice"], meta["placebo"]
    return (all(v["ece"] <= MAX_ECE for v in meta["value"].values())
            and choice["choice_r2_90"][0] > 0
            and choice["policy_gain_90"][0] > 0
            and fake["verdicts"]["clear"] <= 0.01 * fake["rated"])


def patch_is_current(patch: str, trained_on: dict[str, int]) -> bool:
    major, minor = (int(x) for x in patch.split("."))
    newest = max(tuple(int(x) for x in p.split(".")) for p, n in trained_on.items()
                 if n >= 0.05 * sum(trained_on.values()))
    return major == newest[0] and abs(minor - newest[1]) <= MAX_PATCH_AGE


def compact_replay(match: dict, timeline: dict) -> dict:
    """The site's GameReplay. Player names and ids are left out."""
    info, tl = match["info"], timeline["info"]
    events = []
    for e in (e for f in tl["frames"] for e in f["events"]):
        t, pos = round(e["timestamp"] / 1000, 1), e.get("position", {})
        if e["type"] == "CHAMPION_KILL":
            events.append({"t": t, "type": "kill", "killer": e.get("killerId", 0),
                           "victim": e["victimId"], "assists": e.get("assistingParticipantIds", []),
                           "x": pos["x"], "y": pos["y"]})
        elif e["type"] == "ELITE_MONSTER_KILL" and e.get("killerTeamId") in SIDES:
            events.append({"t": t, "type": "objective", "monster": e["monsterType"],
                           "sub": e.get("monsterSubType"), "team": SIDES[e["killerTeamId"]],
                           "killer": e.get("killerId", 0), "x": pos["x"], "y": pos["y"]})
        elif e["type"] == "BUILDING_KILL":
            events.append({"t": t, "type": "building", "building": e["buildingType"],
                           "tower": e.get("towerType"), "lane": e["laneType"],
                           "owner": SIDES[e["teamId"]], "killer": e.get("killerId", 0),
                           "x": pos["x"], "y": pos["y"]})
    return {
        "matchId": match["metadata"]["matchId"],
        "patch": info["gameVersion"],
        "durationS": info["gameDuration"],
        "winner": SIDES[next(p["teamId"] for p in info["participants"] if p["win"])],
        "participants": [{"id": p["participantId"], "champion": p["championName"],
                          "team": SIDES[p["teamId"]], "role": p["teamPosition"]}
                         for p in info["participants"]],
        "frames": [{"t": round(f["timestamp"] / 1000), "p": [
            {"id": int(k), "x": p["position"]["x"], "y": p["position"]["y"], "level": p["level"],
             "gold": p["totalGold"], "cs": p["minionsKilled"] + p["jungleMinionsKilled"],
             "hp": p["championStats"]["health"], "hpMax": p["championStats"]["healthMax"],
             "mp": p["championStats"]["power"], "mpMax": p["championStats"]["powerMax"]}
            for k, p in f["participantFrames"].items()]} for f in tl["frames"]],
        "events": events,
    }


def carried(info: dict, until_ms: int) -> dict[int, list[int]]:
    """Items each player had bought and still held. Riot doesn't log free ones, like rune boots."""
    bags: dict[int, list[int]] = {}
    spent: dict[int, list[tuple[int, int]]] = {}  # parts used up, so an undo can hand them back
    for e in (e for f in info["frames"] for e in f["events"]):
        if not e["type"].startswith("ITEM_") or e["timestamp"] > until_ms:
            continue
        pid, now = e["participantId"], e["timestamp"]
        bag = bags.setdefault(pid, [])
        if e["type"] == "ITEM_PURCHASED":
            bag.append(e["itemId"])
        elif e["type"] == "ITEM_UNDO":
            if e["beforeId"] in bag:
                bag.remove(e["beforeId"])
                last = spent.get(pid, [])
                bag += [i for t, i in last if last[-1][0] - t < 100 and now - t < 60_000]
                spent[pid] = []
            if e["afterId"]:
                bag.append(e["afterId"])
        elif e["itemId"] in bag:  # sold, used, or built into something
            bag.remove(e["itemId"])
            if e["type"] == "ITEM_DESTROYED":
                spent.setdefault(pid, []).append((now, e["itemId"]))
    return bags


def scoreboard(timeline: dict, frame: int, book: ItemBook) -> list[dict]:
    """What a player can check on the in-game scoreboard and by clicking on champions."""
    f = timeline["info"]["frames"][frame]
    bags = carried(timeline["info"], f["timestamp"])
    rows = []
    for key, p in sorted(f["participantFrames"].items(), key=lambda kv: int(kv[0])):
        stats, damage = p["championStats"], p["damageStats"]
        rows.append({
            "id": int(key),
            "armor": stats["armor"],
            "mr": stats["magicResist"],
            "vamp": sum(stats[k] for k in ("lifesteal", "omnivamp", "physicalVamp", "spellVamp")),
            "physical": damage["physicalDamageDoneToChampions"],
            "magic": damage["magicDamageDoneToChampions"],
            "pocket": p["currentGold"],
            "items": [{"id": i, "name": book.name(i)} for i in bags.get(int(key), [])
                      if not {"Trinket", "Consumable"} & set(book.items.get(i, {}).get("tags", []))],
        })
    return rows


def review(match: dict, timeline: dict, pid: int, book: ItemBook, trained: tuple) -> dict | None:
    """None when the game can't be read or the player finished no item."""
    value, jobs, habits, meta = trained
    game = extract(match, timeline, book, for_review=True)
    mine = [d for d in game.decisions if d["pid"] == pid] if game else []
    if not mine:
        return None
    logits = value.logit(game.states, game.minutes)
    trust, current = proven(meta), patch_is_current(game.patch, meta["patches"])
    moments = []
    at = meta["at"]
    for d in mine:
        when = d[at]
        before = float(d["sign"] * logits[when["frame"]])
        context = list(when["context"])
        context[CONTEXT.index("ahead")] = before
        r = rate(jobs, habits, champion=d["champion"], role=d["role"], slot=d["slot"],
                 context=context, job=d["job"])
        usual = habits.items.get(f"{d['champion']}|{match['info']['participants'][pid - 1]['teamPosition']}", {})
        verdict, reason = r["verdict"], None
        if verdict != "thin" and not trust:
            verdict, reason = "unproven", "model"
        elif verdict != "thin" and not current:
            verdict, reason = "unproven", "patch"
        moments.append({
            "t": round(float(game.minutes[when["frame"]]) * 60),
            "boughtAt": round(d["t"]),
            "slot": d["slot"] + 1,
            "item": {"id": d["item"], "name": book.name(d["item"])},
            "job": JOBS[d["job"]],
            "verdict": verdict,
            "reason": reason,
            "best": r["best"] if verdict == "clear" else None,
            "options": [{
                "job": o["job"], "label": LABELS[o["job"]],
                "share": round(o["share"], 3), "comparable": o["comparable"],
                # No numbers leave here unless the model has earned them.
                "effect": {k: round(o[k], 3) for k in ("effect", "low", "high")}
                          if verdict in ("clear", "close") and o["supported"] else None,
                "items": [{"id": i, "name": book.name(i)} for i in usual.get(o["job"], [])
                          if i in book.items],
            } for o in sorted(r["options"], key=lambda o: -o["share"])],
            "situation": {k: round(v, 3) for k, v in zip(CONTEXT, context)},
            "scoreboard": scoreboard(timeline, when["frame"], book),
        })
    return {
        "schema": "howl.item_review/1",
        "playerId": pid,
        "team": "blue" if pid <= 5 else "red",
        "playForwardS": HORIZON_MIN[at] * 60,
        "illustrative": False,
        "evidence": {"games": meta["games"], "patches": sorted(meta["patches"])},
        "moments": moments,
        "replay": compact_replay(match, timeline),
    }


def review_player(root: Path, riot_id: str, model_path: Path, dragon_dir: Path, out: Path) -> int:
    folder = player_dir(root, riot_id)
    if not (folder / "player.json").exists():
        raise SystemExit(f"no saved games for {riot_id}; run `fetch` first")
    puuid = json.loads((folder / "player.json").read_text())["puuid"]
    trained = load(model_path)
    books = {patch_of(p.parent.name): ItemBook.load(p) for p in Path(dragon_dir).glob("*/item.json")}
    out.mkdir(parents=True, exist_ok=True)
    written = 0
    for path in sorted(folder.glob("*_*.json")):
        saved = json.loads(path.read_text())
        info = saved["match"]["info"]
        patch = patch_of(info["gameVersion"])
        book = book_for(patch, books)
        if book is None:
            print(f"skipped {path.stem}: no item list for patch {patch} in {dragon_dir}")
            continue
        pid = next((p["participantId"] for p in info["participants"] if p["puuid"] == puuid), None)
        if pid is None:  # Riot encrypts player ids per key
            print(f"skipped {path.stem}: saved with a different API key; delete it and fetch again")
            continue
        r = review(saved["match"], saved["timeline"], pid, book, trained)
        if r is None:
            print(f"skipped {path.stem}: no completed items to review")
            continue
        (out / f"{path.stem}-{pid}.json").write_text(json.dumps(r))
        written += 1
    return written
