# howl match-event schema (v1)

One JSON document per match, so models can train on any source through one
format. Code: `code/match_events/`. Source of truth for field names:
`code/match_events/schema.py` (stdlib validator included).

| Source | Converter | Status |
| --- | --- | --- |
| Riot match-v5 timeline (+ optional match JSON) | `from_timeline.py` | Tested on `example/ex_timeline` |
| Decoded replays, newer set: `maknee/league-of-legends-decoded-replay-packets` (HF, Apache-2.0, patches 12.22-13.02) | `from_decoded_replay.py` | Checked on real games from all four patches. Games stop partway and have no winner. |
| Decoded replays, older set: `maknee/leaague-of-legends-decoded-replay-packets-s12-unorganized` (HF, Apache-2.0, patches 12.10-12.22) | `from_labelled_replay.py` | Checked on real games from all eleven patches. Whole games, with winner, roles and ranks. Three patches are refused, see below. |
| Our own `.rofl` decoder | none yet | Source kind `rofl` reserved |

## The one rule: absent is not zero

Every document has a `coverage` map with every channel in it
(`positions`, `health`, `ability_casts`, `fog`, `wards`, ...). Status is one of
`full`, `sampled` (with `interval_s`), `partial` (with `notes`) or `absent`.
A timeline match has `ability_casts: absent`, so its empty cast list means
"not observed", never "didn't cast". Unknown fields inside a record are `null`.
Replay coverage is set per match from the packets that are in it: a match with
no `CastSpellAns` packets is also `ability_casts: absent`.

Models trained on a mix of sources must take the coverage mask as input (or
mask losses by it). Otherwise they learn "timeline games are games where nobody
casts spells".

## Shape

```
schema_version  "howl.match_events/1"
source          kind, dataset, patch, match_id, game_id, notes
coverage        {channel: {status, interval_s?, notes?}}
participants    [{pid 1-10, team 100|200|null, team_source, champion, puuid, riot_id, net_id, role?, rank?}]
samples         [{t, pid, pos{x,y}, hp, hp_max, mana, mana_max, gold, total_gold, xp, level, cs, jungle_cs, stats, approx}]
events          [{t, type, ...}]   sorted by t; types and required fields in schema.EVENT_TYPES
result          {winning_team, duration_s, source?}
```

Times are seconds from game start. Positions use Riot map units; replay
packets' `z` axis becomes `y`. Units are `"p3"` (participant 3) or
`"n<net_id>"` (replay unit not mapped to a participant).

`team` follows Riot's convention, which flips by event: on
`elite_monster_kill` it is the side that took the monster, on `building_kill`
and `turret_plate` it is the side that lost the building.

Timeline events without a type of their own yet (objective bounties, dragon
soul, transforms) are kept as `other`, with `source_type` and the `raw` event.

## What each source can see

| Channel | Timeline | Newer replay set | Older replay set |
| --- | --- | --- | --- |
| match result | full | **absent** | full |
| rank and role | not copied yet | absent | yes, from the result page |
| ability casts, attacks, damage | absent | full | full |
| cooldowns | absent | sampled 60 s, seconds left per slot | absent |
| positions, movement orders | sampled 60 s, no orders | 13.01 only, sampled 1 s from move orders (`approx: true`) | 12.10 only, same way |
| hp / mana / xp | sampled 60 s | partial, on change | partial, on change |
| gold | sampled 60 s | partial, missing for about the first ten minutes | partial, same way |
| cs | sampled 60 s | absent | absent |
| fog enter/leave | absent | full, meaning UNVERIFIED | full, meaning UNVERIFIED |
| wards | times and owner, no position | position and type, no owner | position and type, no owner; most patches don't say when a ward ended |
| champion kills | full, with killer and assists | absent | absent |
| items | full | partial (RemoveItem does not say sold vs consumed) | partial, same way |
| objectives | full | turrets only for now | turrets only for now |
| skill points | full | absent | absent |

Two gaps in the replay sets matter more than the rest:

- **Who moved is usually lost.** Outside 12.10 and 13.01 the move packets don't
  say which unit moved, so there is no continuous walking path. Every cast and
  attack still has its exact position, so positions between them can be
  estimated.
- **Champion deaths are not in the packets.** Health reaching 0 is not a safe
  stand-in; it misses many deaths.

Each cast carries its spell's full cooldown, so readiness can be worked out
from the casts even where cooldowns are `absent`.

## Where win/loss comes from

`match_events/outcome.py` settles the winner and writes down how it knows, in
`result.source`. It asks two sources, in this order:

1. `recorded`: the result published with the game. Older set only.
2. `ending`: the side that broke more of the other's nexus turrets. It stays
   silent when none fell, which is common, because many games end in surrender.

If the two disagree, the game gets no winner. A game without one has
`match_result: absent`, and `validate` rejects any other combination. To change
where winners come from, reorder `SOURCES` or add a function to it. Models only
read `result` and `coverage.match_result`.

Routes looked at and not used:

- **Looking games up at Riot.** The newer set has no match ids, and Riot
  deletes matches after two years, so neither set can be looked up any more. It
  does work for recent replays that users bring themselves.
- **Estimating the winner from the state where the recording stops.** This
  could label the newer set, but the label would only repeat what gold, towers
  and levels already say. A good cast or position that never turns into gold
  would count for nothing, and that is what replays are for.
- **Gold swing over the next few minutes.** Same problem, and it rewards greed
  over winning. It also can't be read as "win probability lost".

## Implications worth deciding on

1. **One winner is a thin signal.** Ten players and hundreds of decisions share
   one win or loss. A single game says almost nothing about a single decision,
   so the ratings need many similar moments, not many labels per moment.
2. **Both sets are from 2022 and early 2023.** Good for mechanics, spacing and
   cast timing, which change slowly. Weak for items and champion advice, which
   change every patch. This fits per-decision-type models: train mechanics on
   replays, items on fresh timelines.
3. **The older set is high-ranked play.** Nearly everyone in it is Diamond or
   above, so it can't show how lower ranks differ. Rank cohorts still need
   timeline data.
4. **No player identity, on purpose.** Both sets contain account names; the
   converters drop them. The per-player vector can only be learned from
   timeline data, or from replays users upload themselves later.
5. **Three older patches are refused.** In 12.17, 12.18 and 12.22 the clock
   stops a few seconds into every 30-second block, so nobody knows when a cast
   happened. That is a third of the older set. In 13.02 of the newer set only
   casts and some attacks lost their time; they take the time of the packet
   before them, about a tenth of a second off at most.
6. **Team comes from id order.** The game numbers blue's five champions first.
   Checked against turret kills and champion damage, which always cross sides.
7. **Fog meaning is unknown.** Champions of both teams appear in the fog
   packets, but what each packet says about which team can see is not settled.
   Settle that before building vision features.
8. **Interpolated positions are approximate.** Puzzles should keep pausing
   on exact data (move order times, or minute marks for timeline games), the
   same rule already decided for the UI.

## Running it

The files come from Hugging Face. A cloud container needs
`us.aws.cdn.hf.co` on its list of allowed hosts.

```
cd code
uv pip install huggingface_hub

# older set: whole games with winners, one file per game
python -m match_events.from_labelled_replay fetch 12.14/<file>.xz --local-dir ~/data/lol-replays-s12
python -m match_events.from_labelled_replay convert ~/data/lol-replays-s12/12.14/*.xz -o ~/data/howl-events/s12

# newer set: partial games without winners, about 25 games per file
python -m match_events.from_decoded_replay fetch 12_22/batch_001.jsonl.gz --local-dir ~/data/lol-replays
python -m match_events.from_decoded_replay convert ~/data/lol-replays/12_22/batch_001.jsonl.gz -o ~/data/howl-events/12_22 --max-games 50

python -m match_events.from_timeline ../example/ex_timeline --match ../example/ex_match -o /tmp/ex.json
```

Outputs stay private (local disk or a private Kaggle dataset), same as other
training data.
