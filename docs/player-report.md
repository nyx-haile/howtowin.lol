# Player reports

One player's recent ranked games in, a personal coaching report out: the habits
that repeat, the minutes they happened, one thing to try, and champions to try.

Code: `code/player_report/`. Page: `/report`, `site/src/lib/report/`. The only
report in this repo is `samples/sample.json`, made from invented games by
`python -m player_report.fake`. Real reports, benchmarks and check results are
git-ignored, and production builds leave them out.

## How a habit gets into a report

1. **Measured the same way for everyone.** `extract.py` turns a match and its
   timeline into counts: CS, gold in pocket, time dead, wards and so on.
   Everything is recorded by Riot. Nothing is read from between minute marks
   except deaths, which carry their own time and place.
2. **Compared fairly.** The player is compared with their own rank, in their
   role, on the champions they played.
3. **It repeats.** `benchmark.py` splits luck from lasting differences between
   players. A habit needs a reliability of 0.5 over 20 games. Several popular
   coaching topics fail this, and the page lists them as looked at and left out.
4. **It separates ranks.** Win rate can't show what matters, because matchmaking
   keeps everyone near 50%. So a regression asks which habits differ between
   ranks with the others held equal. A habit whose weight isn't clear is never
   stated, however unusual the player is.
5. **We're sure enough.** With few games the gap is shrunk toward normal. It is
   stated only at 90% confidence. If nothing passes, the page says so.

The main finding is the gap times the rank weight, not the biggest gap.

## What the report does not claim

- That changing a habit makes you climb. Step 4 is a pattern between ranks.
- That a suggested champion wins more. Suggestions come from what players with a
  similar pool also play. `check_suggestions` compares them with naming the most
  popular champions.
- That one death caused a swing. The estimated chance of winning is the whole
  team's, over about three minutes.

## Checks

`benchmark` prints and saves three: how well habits explain rank for players it
hasn't seen, whether what half of a player's games says holds in the other half,
and how often suggestions name a champion that was hidden.

## Averages go stale, habits less so

The public all-ranks set is from mid-2025. Riot changes minion timing and gold
between seasons, so a current player needs current averages. `crawl` collects
recent games from Iron to Diamond on your own key, and `refresh` replaces the
averages while keeping what needs thousands of players to measure. Until then
the page warns that the comparison is from an older season.

## Running it

```
cd code
uv run python -m player_report.cli corpus       # public set, about 200 GB streamed, 1 GB or less kept
uv run python -m player_report.cli benchmark
export RIOT_API_KEY=...                         # personal use only
uv run python -m player_report.cli crawl --platform na1
uv run python -m player_report.cli refresh
uv run python -m player_report.cli report --riot-id "Name#TAG" --platform na1
uv run python -m player_report.cli report --riot-id "Name#TAG" --offline --role TOP --season 15
cd ../site && bun run dev                       # open /report
```

`corpus` can be stopped at any point. A quarter of the set is enough.
