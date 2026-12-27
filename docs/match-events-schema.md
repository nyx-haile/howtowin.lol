# howl match-event schema (v1)

One JSON document per match, so models can train on any source through one
format. Code: `code/match_events/`. Source of truth for field names:
`code/match_events/schema.py` (stdlib validator included).

| Source | Converter | Status |
| --- | --- | --- |
| Riot match-v5 timeline (+ optional match JSON) | `from_timeline.py` | Tested on `example/ex_timeline` |
| Decoded replay packets, `maknee/league-of-legends-decoded-replay-packets` (HF, Apache-2.0, patches 12.22-13.03) | `from_decoded_replay.py` | Written against the dataset's `packets.py` and its own reader (PyPI `league-of-legends-decoded-replay-packets-gym` 0.1.2); tested on synthetic packets only. Run `inspect` on himalayas first. |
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
participants    [{pid 1-10, team 100|200|null, team_source, champion, puuid, riot_id, net_id}]
samples         [{t, pid, pos{x,y}, hp, hp_max, mana, mana_max, gold, total_gold, xp, level, cs, jungle_cs, stats, approx}]
events          [{t, type, ...}]   sorted by t; types and required fields in schema.EVENT_TYPES
result          {winning_team, duration_s}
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

| Channel | Timeline | Decoded replay |
| --- | --- | --- |
| positions | sampled 60 s | sampled 1 s, interpolated from move orders (`approx: true`) |
| hp / mana / gold / xp / cs | sampled 60 s | partial, from Replication packets (names UNVERIFIED) |
| ability casts, attacks, cooldowns, damage | absent | full |
| movement orders | absent | full |
| fog enter/leave | absent | full (perspective UNVERIFIED) |
| wards | times + owner, no position | position + type, no owner |
| kills | full, with killer and assists | deaths only, killer must be derived from damage |
| items | full | partial (RemoveItem does not say sold vs consumed) |
| skill points, objectives | full | absent for now (objectives derivable from unit deaths) |
| match result | full | **absent** |

## Implications worth deciding on

1. **No win/loss in the replay set.** The planned rating ("win probability
   lost versus the best option") needs outcome labels. Replay-only matches
   need either a join to Riot match ids (not in the packets; old matches may
   be past Riot's retention) or a proxy label such as gold/objective swing
   over the next N minutes. This is the biggest open question.
2. **The replay set is from patches 12.22-13.03 (late 2022 / early 2023).**
   Good for mechanics, spacing, fog and cast-timing models, which change
   slowly. Weak for itemisation and champion-specific advice, which change
   every patch. This fits per-decision-type models: train mechanics on replay
   data, itemisation on fresh timelines.
3. **No player identity or rank in the packets.** The per-player vector can
   only be learned from timeline/match data, or from replays users upload
   themselves later.
4. **Team is inferred** from each hero's first position (fountain corner),
   since `CreateHero` has no team. `team_source` records how it was set.
5. **Fog perspective is unknown.** If a replay records only one team's
   vision, "what could you have known here" is only answerable for that team.
   Check with `inspect` before building vision features.
6. **Interpolated positions are approximate.** Puzzles should keep pausing
   on exact data (move order times, or minute marks for timeline games), the
   same rule already decided for the UI.

## Running on himalayas

```
cd code
uv pip install huggingface_hub
python -m match_events.from_decoded_replay fetch 12_22/batch_001.jsonl.gz --local-dir ~/data/lol-replays
python -m match_events.from_decoded_replay inspect ~/data/lol-replays/12_22/batch_001.jsonl.gz --max-games 3 > inspect.json
# fix REPLICATION_FIELDS / _WARD_NAMES / _FIELD_ALIASES from inspect.json, then:
python -m match_events.from_decoded_replay convert ~/data/lol-replays/12_22/batch_001.jsonl.gz -o ~/data/howl-events/12_22 --max-games 50
python -m match_events.from_timeline ../example/ex_timeline --match ../example/ex_match -o /tmp/ex.json
```

Outputs stay private (local disk or a private Kaggle dataset), same as other
training data.
