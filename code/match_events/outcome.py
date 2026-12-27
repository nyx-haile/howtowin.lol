"""Decide who won a match, and write down how we know.

Replay packets never say who won, so the winner has to come from somewhere
else. Each source below is a function of the document and of whatever the file
said about the game; it returns 100, 200 or None for "can't tell". `settle`
asks them in order and writes the answer into the document.

To change where winners come from, reorder SOURCES or add a function to it.
Converters call `settle`; models only read `result` and
`coverage.match_result`, so nothing else has to change.
"""

from __future__ import annotations

from collections import Counter


def recorded(doc: dict, game_info: dict) -> int | None:
    """The result published with the game (labelled replay set only)."""
    result = (game_info.get("blue_win"), game_info.get("red_win"))
    return {("Victory", "Defeat"): 100, ("Defeat", "Victory"): 200}.get(result)


def ending(doc: dict, game_info: dict) -> int | None:
    """The side that broke more of the other's nexus turrets.

    Silent when none fell, which is what a surrender looks like, and also what
    a recording that stops mid-game looks like. Turret or gold leads are left
    out on purpose: they name the side that is ahead, not the side that won.
    """
    lost = Counter(e.get("team") for e in doc["events"]
                   if e["type"] == "building_kill" and e["building"] == "nexus_turret")
    if lost[100] == lost[200]:
        return None
    return 200 if lost[100] > lost[200] else 100


# name -> (source, coverage status, note). First answer wins.
SOURCES = {
    "recorded": (recorded, "full", None),
    "ending": (ending, "partial", "inferred from the nexus turrets that fell"),
}


def settle(doc: dict, game_info: dict | None = None, sources=tuple(SOURCES)) -> dict:
    """Set the document's winner from the first source that knows it.

    If two sources name different winners the match gets none: one unlabelled
    game costs less than one trained on the wrong side.
    """
    answers = {name: SOURCES[name][0](doc, game_info or {}) for name in sources}
    known = {name: team for name, team in answers.items() if team is not None}
    result, coverage = doc["result"], doc["coverage"]
    result["winning_team"] = result["source"] = None
    if not known:
        coverage["match_result"] = {"status": "absent", "notes": "no source knows who won"}
    elif len(set(known.values())) > 1:
        coverage["match_result"] = {"status": "absent", "notes": f"sources disagree: {known}"}
    else:
        name = next(iter(known))
        _, status, note = SOURCES[name]
        result["winning_team"], result["source"] = known[name], name
        coverage["match_result"] = {"status": status, **({"notes": note} if note else {})}
    return doc
