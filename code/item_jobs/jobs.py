"""Map completed items to the job they do.

The decision we rate is the job ("buy armor", "cut their healing"), not the
item. Several items share a job, so the advice leaves the build open, and the
evidence pools across champions instead of splitting into tiny per-item cells.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

JOBS = ["damage", "bruiser", "pen", "antiheal", "armor", "mr", "health", "support"]
JOB_INDEX = {j: i for i, j in enumerate(JOBS)}

LABELS = {
    "damage": "More damage",
    "bruiser": "Damage with some health",
    "pen": "Get through their resistances",
    "antiheal": "Cut their healing",
    "armor": "Armor",
    "mr": "Magic resist",
    "health": "Health",
    "support": "Help teammates",
}

MIN_COMPLETED_GOLD = 2000
SUMMONERS_RIFT = "11"
_RESIST = re.compile(r"(\d+)\s+(Armor|Magic Resist)(?!\s*Pen)")


def _plain(description: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", description or ""))


def item_job(item: dict) -> str | None:
    """The single job of a completed item, or None if it isn't one."""
    if (
        not item.get("maps", {}).get(SUMMONERS_RIFT)
        or not item["gold"].get("purchasable")
        or item["gold"]["total"] < MIN_COMPLETED_GOLD
        or item.get("into")
        or "Boots" in item.get("tags", [])
        or item.get("requiredAlly")
    ):
        return None
    tags = set(item.get("tags", []))
    text = _plain(item.get("description", ""))
    resist = {"Armor": 0, "Magic Resist": 0}
    for amount, name in _RESIST.findall(text):
        resist[name] = max(resist[name], int(amount))

    if "Wounds" in text:
        return "antiheal"
    if "Heal and Shield Power" in text or (
        {"ManaRegen", "SpellDamage"} <= tags and "Mana" not in tags  # Rod of Ages has both
    ):
        return "support"
    if resist["Armor"] and resist["Magic Resist"]:
        # Aura items carry both resists for the team; Jak'Sho carries both for you.
        return "support" if item["gold"]["total"] < 2500 else "health"
    if resist["Armor"]:
        return "armor"
    if resist["Magic Resist"]:
        return "mr"
    if tags & {"ArmorPenetration", "MagicPenetration"}:
        return "pen"
    offensive = tags & {"Damage", "SpellDamage", "CriticalStrike", "AttackSpeed"}
    if "Health" in tags:
        return "bruiser" if offensive else "health"
    return "damage" if offensive else None


class ItemBook:
    """Data Dragon item.json for one patch."""

    def __init__(self, data: dict, version: str):
        self.version = version
        # Ids of 100000 and up are other modes' copies of the same items.
        self.items = {int(k): v for k, v in data.items() if int(k) < 100000}
        self.jobs = {i: j for i, v in self.items.items() if (j := item_job(v))}

    @classmethod
    def load(cls, path: str | Path) -> "ItemBook":
        doc = json.loads(Path(path).read_text())
        return cls(doc["data"], doc.get("version", ""))

    def name(self, item_id: int) -> str:
        return self.items.get(item_id, {}).get("name", f"Item {item_id}")
