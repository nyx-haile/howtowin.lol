"""Every sentence template in a report. Rules, from docs/site_copy_guide.md:
describe behaviour rather than the person, give the player's own numbers, and
never promise that a change wins games.
"""

ROLE = {"TOP": "top", "JUNGLE": "jungle", "MIDDLE": "mid", "BOTTOM": "bot", "UTILITY": "support"}

# weak / strong: the headline when the player sits below or above their peers.
# champion: how games on a champion differ when it sits below or above normal.
# unit: how a number reads. cue: one thing to do. why: what it costs, as fact.
HABIT = {
    "farm_early": {
        "name": "CS at 10 minutes", "digits": 0, "unit": "CS",
        "weak": "You fall behind on farm in the first ten minutes",
        "strong": "Your early farm is ahead of your rank",
        "why": "Early CS is gold you get without having to win a fight for it.",
        "cue": "Before each move away from your farm, name what you are leaving behind. "
               "If a wave or camp is about to be lost, take it first.",
        "champion": ("Players farm less in the first ten minutes on this champion.",
                     "Players farm more in the first ten minutes on this champion."),
    },
    "farm_mid": {
        "name": "CS per minute after 14:00", "digits": 1, "unit": "CS a minute",
        "weak": "Your farm drops off once lanes break up",
        "strong": "You keep farming after lanes break up",
        "why": "After towers start falling nobody owns a lane, so waves and camps go to whoever plans for them.",
        "cue": "When a fight or objective ends, pick the nearest wave or camp before you pick the next fight.",
        "champion": ("Players farm less after 14:00 on this champion.",
                     "Players farm more after 14:00 on this champion."),
    },
    "time_dead": {
        "name": "Share of the game spent dead", "digits": 0, "unit": "%",
        "weak": "You spend too much of the game dead",
        "strong": "You stay alive more than your rank does",
        "why": "While you are dead you earn nothing and your team plays four against five.",
        "cue": "After 14:00, count the enemies you can see before you cross the river. If three are missing, wait.",
        "champion": ("Players spend less of the game dead on this champion.",
                     "Players spend more of the game dead on this champion."),
    },
    "pocket": {
        "name": "Gold carried around unspent", "digits": 0, "unit": "gold",
        "weak": "You carry a lot of gold without spending it",
        "strong": "You turn gold into items quickly",
        "why": "Gold in your pocket does nothing in a fight. The same gold as an item does.",
        "cue": "Decide your next purchase as you leave base. When you can afford it, "
               "clear the wave or camp in front of you and go back.",
        "champion": ("Players spend their gold sooner on this champion.",
                     "Players carry more unspent gold on this champion."),
    },
    "first_back": {
        "name": "First trip back to base", "digits": 1, "unit": "min",
        "weak": "Your first trip back comes late",
        "strong": "You get your first items early",
        "why": "Until that first trip you are fighting with your starting items.",
        "cue": "Plan the first trip back around the wave or clear that ends nearest to 4:00.",
        "champion": ("Players go back to base earlier on this champion.",
                     "Players go back to base later on this champion."),
    },
    "grouped": {
        "name": "Time near two or more teammates after 14:00", "digits": 0, "unit": "%",
        "weak": "You are away from your team more than your rank is",
        "strong": "You stay close to your team after lane",
        "why": "Being alone can be right when you are taking something for it.",
        "cue": "When you go to a side lane after 14:00, say what you want from it. "
               "Leave as soon as you have it.",
        "champion": ("Players are apart from their team more on this champion.",
                     "Players stay closer to their team on this champion."),
    },
    "wards": {
        "name": "Wards placed per 10 minutes", "digits": 1, "unit": "wards",
        "weak": "You place fewer wards than your rank does",
        "strong": "You ward more than your rank does",
        "why": "Wards show you a gank or a rotation while there is still time to react. This counts wards you place, not time with a sweeper.",
        "cue": "Every time you leave base, place your first ward before your first fight.",
        "champion": ("Players ward less on this champion.",
                     "Players ward more on this champion."),
    },
    "wards_cleared": {
        "name": "Enemy wards cleared per 10 minutes", "digits": 1, "unit": "wards",
        "weak": "You leave enemy wards standing",
        "strong": "You clear more enemy wards than your rank does",
        "why": "An enemy ward tells five people where you are.",
        "cue": "Carry a sweeper when you can, and use it before a dragon or Baron comes up.",
        "champion": ("Players clear fewer wards on this champion.",
                     "Players clear more wards on this champion."),
    },
    "control_wards": {
        "name": "Control wards bought per 10 minutes", "digits": 1, "unit": "control wards",
        "weak": "You buy few control wards",
        "strong": "You buy more control wards than your rank does",
        "why": "A control ward costs 75 gold and stays until someone clears it.",
        "cue": "Buy one on each trip back when you don't have one placed.",
        "champion": ("Players buy fewer control wards on this champion.",
                     "Players buy more control wards on this champion."),
    },
}
PERCENT = {"grouped"}   # stored as a share of 1

# What a player's deaths have in common, once there are too many of them.
# Used in place of the farm cue when a laner's low farm comes with early deaths.
EARLY_DEATHS_CUE = ("Until your first item, when your opponent can kill you, give up the CS you can't reach safely. "
                    "Losing a few minions costs less than a death does.")

DEATHS = {
    "lane_deaths": ("Many come before 14:00", "deaths before 14:00 per game"),
    "deep_deaths": ("Many are in the enemy half after lane", "deaths in the enemy half per 10 minutes after 14:00"),
    "again": ("They come in pairs", "deaths within 3 minutes of the last one, per 10 minutes"),
    "rich_deaths": ("You often die before spending", "deaths holding 1,300 gold or more, per 10 minutes"),
}

NOT_A_HABIT = {
    "caught": "Getting caught by two or more enemies",
    "objective_deaths": "Dying just before a dragon or Baron",
    "ganked": "Dying to ganks",
    "fights_missed": "Missing team fights",
}

MONSTER = {"DRAGON": "a dragon", "BARON_NASHOR": "Baron", "RIFTHERALD": "Rift Herald", "ATAKHAN": "Atakhan"}


def clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def show(key: str, value: float) -> str:
    h = HABIT[key]
    n = value * 100 if key in PERCENT else value
    text = f"{n:,.{h['digits']}f}"
    return text + "%" if h["unit"] == "%" else f"{text} {h['unit']}"


def next_tier(tier: str, tiers: list[str]) -> str | None:
    i = tiers.index(tier) + 1
    return tiers[i] if i < len(tiers) else None
