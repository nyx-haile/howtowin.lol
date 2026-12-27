# Item jobs: the first rated decision

One question, asked each time a player is about to finish an item: **what
should this item do for you here?** Code: `code/item_jobs/`. Pages: `/items`, and
`/review` for the public walkthrough on the two samples.

## Status

The pipeline works end to end. **The ratings are not validated, so the product
does not show any on real games.** The two sample reviews use a real game with
made-up comparison numbers, and say so.

The checks, always on games held out of the fit (`evaluate.py`):

- Win probability is calibrated, overall and in every 5-minute bucket.
- Knowing the choice predicts the board 4 minutes later better than the board alone.
- Always taking the top-rated job would have gone better.
- Shuffled choices give almost no "clear" verdicts.

`proven()` tests all of these. Folds split by game. The report also scores the
choices of players who appear in no training game, but does not gate on it:
ladder games share too many players to split cleanly by both.

Percent and flat penetration are separate jobs. Percent gains value as enemy
resistances rise and flat loses it, so one pooled effect would cancel out.

Results are kept out of this repository, because it is public and training
results are private. A real possible outcome is that item gaps are small and
"one move far better" is rare for items.

`review.proven()` holds the gate. A model that fails it, or a game more than
two patches from the training data, gives "We can't rate this one yet" with no
numbers.

## Why items first

- The choice is recorded exactly. Recalls are not in the timeline and must be
  inferred; map position is one sample a minute.
- What matters is on the scoreboard (enemy damage, armor, items), so advice
  doesn't rest on things the player couldn't see. Positions would need a guess
  about fog of war.
- What it can't see: ability healing, free items such as rune boots, skill
  matchups, and why the player chose.

## Why the job, not the item

| Choice | What it says | What it leaves unsaid |
| --- | --- | --- |
| Rate "armor" or "cut healing" instead of one item | Learn the reason, then pick your item | We don't say which armor item is better |
| Offer every job comparable players pick at least 5% of the time | There are several ways to play this | A good but rare idea is never shown |
| "Has gone clearly better", never "correct" or "optimal" | This is a pattern in games | It isn't proof that the item caused it |
| Say "no clear winner" often | We only speak when we know | Some reviews will have nothing to teach |

Pooling by job also gives far more evidence per comparison than champion-by-item
cells, and keeps builds varied, which Riot's policy asks of products.

## Method

1. `extract.py`: each completed item is a decision. Its state is the last minute
   mark before the purchase, which is also where the replay pauses.
   Many parts are often bought by then, so training also scores the same
   decisions from the minute mark before their first part (`first_part`). That
   asks the question while it is still open, but judges it later, and items
   that were started and never finished are missing from both.
2. `ValueModel`: logistic win probability from gold, XP, kills, towers and
   objectives.
3. `JobModel`: the change in win log-odds 4 minutes later (10 from the first
   part). Outcome and choice are
   first regressed on the situation and champion, out of fold, and only the
   leftovers are compared. Whole games are resampled for the intervals.
4. `rate()`: "clear" needs an interval above 0.25 log-odds and a 0.15 lead over
   the runner-up, with 200 comparable choices.

## Provisional answers to the rating spec's open calls (section 6)

| Call | Used here | Where to change it |
| --- | --- | --- |
| Gap unit | Log-odds inside, points of win chance on the page | `points()` in `itemReview.ts` |
| Rank cohorts | None yet | needs `crawl` data |
| Fog | Not needed for items | |
| Rebalance the corpus first | `crawl` collects Iron to Diamond evenly | `riot.py` |

Different from the spec: the choice is the completed item's job, not the exact
item, and the replay asks at the purchase, not at the first component. Training
reports both, in `report["at"]`, so the better one can be picked on evidence.

## Running it

```
cd code
uv run python -m item_jobs.cli items 16.6.1 16.7.1      # item lists for the corpus patches
uv run python -m item_jobs.cli train --raw-db ../data/raw_matches.db
export RIOT_API_KEY=...                                  # developer.riotgames.com
uv run python -m item_jobs.cli items                     # current patch
uv run python -m item_jobs.cli crawl --platform na1      # current, rank-balanced games
uv run python -m item_jobs.cli fetch --riot-id "Name#TAG" --platform na1
uv run python -m item_jobs.cli review --riot-id "Name#TAG"
cd ../site && bun run dev                                # open /items
```

Models, reports and players' games go to `data/item_jobs/` and
`site/local-reviews/`. Both are git-ignored, and production builds leave the
second one out. Riot doesn't allow serving other players on a personal key, so
nothing here answers web requests.
