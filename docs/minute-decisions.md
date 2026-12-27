# Recall timing and map zone: tests for a second decision type

Two decisions come up every minute: recall or stay, and where to be next. This
code tests whether either could be rated the way `item_jobs` rates items, using
the definitions in the rating spec (sections 4.2 and 4.3). It doesn't rate
anyone's games and nothing in the site uses it.

Results are kept out of this repository, because it is public and results are
private.

## What it checks

| Question | How |
| --- | --- |
| Does minute data show the decision? | `audit.py`. Recalls: minute marks that land while a player stands in the fountain are a random spot check, and show how many visits leave no purchase behind. Zones: hide one mark and see whether its neighbours give it away. |
| Does the choice change win chance? | `effects.py`. Predict the choice and the outcome from the situation on other games, then compare what is left over. Scored on the board a few minutes later and on the final result. |
| Does the best choice depend on the situation? | Following the rated option has to beat one fixed rule for everyone. |
| Would we be fooled? | The same test on choices made by a coin flip has to find nothing. |

## Three traps in this data

1. **Survivors look smart.** Only players who live long enough can recall, so
   counting every death as "stayed" makes recalling look good. `planned()` gives
   some deaths back to "was about to recall".
2. **Position is a result as well as a choice.** Players stand in the enemy base
   because they just won a fight. `zone_report` scores the minute before the
   position was recorded, which being there can't have caused, next to the
   minutes after it. That rates being in a zone, not the risk of getting there.
3. **Shopping empties the purse.** If the win model values unspent gold, it
   punishes the recall itself, so the player's own purse is left out.

## Which open calls in the spec this depends on

| Call | Used here | If it changes |
| --- | --- | --- |
| Gap unit | Log-odds, with the final result alongside | The bar for a "clear" moment moves |
| Rank cohorts | None, both sources are mostly Master and above | Nothing here speaks for lower ranks |
| Fog | Not needed. Only the player's own position and team totals are used, plus how many players are near when the source has it | A zone model that uses enemy positions would need it |
| Rebalance the corpus first | Not done | Same as rank cohorts |

## Running it

```
cd code
uv run python -m minute_decisions.cli --raw-db ../data/raw_matches.db --out ../data/minute_decisions/report.json
```

`--public <folder>` reads the unzipped Kaggle set
`nathansmallcalder/league-of-legends-ranked-post-match-and-timeline` (MIT)
instead, and needs `polars`. It has more games but no health, mana or nearby
players, which are what most often decide a recall. Reports hold totals only and
go to `data/minute_decisions/`, which git ignores.
