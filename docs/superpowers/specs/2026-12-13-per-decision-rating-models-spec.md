# Per-Decision Rating Models Spec

**Status:** Draft for Nyx's review. Nothing here has been trained or run.
**Date:** 2026-12-13
**Relates to:** `2026-04-21-canonical-world-model-spec.md` (the Plan B RSSM line). This spec does not replace the world model; it defines the product-facing models that answer Nyx's 2026-11-22 requirement. The Plan B RSSM (AUC 0.884) is left as is and is not retrained.
**Data rule:** datasets and results stay private. Kaggle GPUs are allowed for compute, but nothing in this spec is published.

## 1. The requirement, restated precisely

For each player `p`, at each decision point `t` in a game, and for each decision family `d`:

1. **Optimal decision** `a_best(p, t, d)`: the action in family `d` with the highest estimated value at `t`.
2. **Suboptimality rating** `gap(p, t, d) = Q_d(s_t, a_best) - Q_d(s_t, a_actual)`, with an uncertainty interval.

Families get **separate models**. They share only two things: the state encoder's raw features and the value currency (section 2).

What this commits us to, said out loud:

- "Optimal" can only mean **best among actions that comparable players actually took in comparable states**. We learn from observational match data, so the model cannot discover a move nobody makes. A recommendation outside the data's support is a guess and is suppressed (section 2.4).
- "Per minute" is the cadence of the state snapshot, not of every family. Itemisation decides at shop visits, recall decides on a per-minute hazard, map zone decides every minute. Each family defines its own decision points below.
- A rating is a claim about **this state**, not about the player's skill. Turning ratings into a profile is a separate step (section 3) and has policy constraints.

## 2. Shared machinery

### 2.1 Currency: calibrated win probability

`V(s)` is a calibrated estimate of P(team wins | state `s`), trained on all anchors from the private corpus. Inputs are the per-minute frame state (all 10 participants' gold earned, XP, level, position, `championStats` incl. health/power, items held, structures, objectives, minute, patch). Calibration is a hard requirement (ECE reported per minute bucket), because every gap is a difference of two `V` values. Use gold earned, not gold in hand: shopping empties the purse, so a `V` that reads it rewards or punishes the recall itself. Gold in hand belongs in a family's own inputs.

Implication: a mistake in a game that is already 95% decided moves `V` very little. Measured in raw probability, stomps produce almost no lessons, and losing players get fewer, smaller ratings. **Proposal:** report gaps in **log-odds** (`logit V`) as the primary unit and show probability only in UI copy. Unsaid consequence of not doing this: the product quietly stops coaching players in lopsided games, which are most low-elo games.

### 2.2 Action value: `Q_d(s, a)`

`Q_d(s_t, a) = E[ logit V(s_{t+H}) | s_t, a ]`, a model per family that predicts the value `H` minutes later given the state and an action from that family's action set.

- **Horizon `H`:** default 3 minutes, set per family (below). Short horizons are less noisy and attribute credit better, but undervalue choices that pay off late (a scaling item). Long horizons, up to the final result, have huge noise and blame you for your teammates. We bootstrap from `V` at `t+H` instead of the final result, so `Q` inherits any bias in `V`. That is the price of a tractable variance.
- **Confounding:** good players pick good actions and are also in good states. A naive regression credits the action for the state. Mitigations, in order of cost: (1) condition on the rich state and cohort (rank tier); (2) estimate the propensity `π_d(a | s, cohort)` with a behaviour model and use a doubly robust estimator for the gap; (3) for families with a natural experiment (e.g. item stock, patch changes to an item), use it as a check. We will not claim causal effects without (2).
- **Best of noisy estimates:** `a_best` is the highest of several uncertain values, so scoring it with the same estimates overstates every gap. A model with no signal would still tell every player they lose value. Pick `a_best` with one half of the training games and score it with the other half.
- **Uncertainty:** a 5-member ensemble (bootstrap over games, not anchors, since anchors in one game are correlated). The gap interval is the ensemble's 10th–90th percentile. A gap whose interval includes 0 is "no lesson", not "good play".

### 2.3 Cohort

`Q` and `π` condition on a **rank-tier cohort** (Iron–Silver, Gold–Plat, Emerald–Diamond, Master+). Without this, "best" means "what Master players do", which can be wrong for a Silver game where opponents do not punish the same things. The current corpus is 67% Master+ and under 1% Iron–Diamond, so **low cohorts have no support today**. Rebalancing the corpus is a prerequisite, not a nicety.

### 2.4 Support rule

`a_best` is only reported if `π_d(a_best | s, cohort) ≥ 0.05` and at least 200 training decisions share its state bin. Otherwise the family reports "not enough comparable games". This is what keeps the "chess puzzle" promise honest: a puzzle needs one move clearly better than the rest **and** enough evidence that the move is actually available in that position.

### 2.5 Puzzle selection

A moment becomes a puzzle when `gap` lower bound ≥ 0.25 logits (about 6 points of win probability at 50%) **and** the best action beats the second-best by ≥ 0.15 logits. The second condition is the "one move far better than the rest" property. Without it, we'd show moments where three moves are all fine and grade the user on noise.

## 3. The per-player vector, specified

Nyx flagged the old "learnable per-puuid residual embedding" as underspecified. The problem was that it mixed two jobs. This spec separates them.

### 3.1 It is an output, not an input to rating

The player vector **does not feed `V`, `Q`, or `π`** used for rating. If it did, the model could explain a habitual mistake away as "players like you lose from here", and the gap would shrink precisely for the players who make the mistake most. Rating uses only state and cohort.

### 3.2 What it is

`u_p ∈ R^{F × 2}`, two numbers per decision family `f`:

- `mean_gap[p, f]`: the player's average log-odds lost per decision in family `f`, partially pooled towards the cohort mean (empirical Bayes: a normal hierarchical model with family-specific variance learned across all players). A player with 3 games is shrunk heavily to the cohort; one with 50 games mostly speaks for themselves. Unseen players get the cohort mean, which is zero-safe.
- `style[p, f]`: the player's systematic deviation from the cohort's action distribution, the average KL or log-ratio between `p`'s choices and `π_f(· | s, cohort)`. This captures "what the vector learns" literally: **how this player's choices differ from comparable players in comparable states**, independent of whether the difference costs them.

The pair is what makes a lesson: high `style` and high `mean_gap` in a family is a costly habit; high `style` with low `mean_gap` is a harmless or even good quirk, which we should not "correct".

### 3.3 How it is learned

Not by gradient descent on an embedding table. It is a posterior computed from the player's rated decisions, recomputed after each new game. This is cheap (no GPU), explainable (every number traces back to listed moments), and cannot leak identity into the game model.

An optional later step: a learned low-dimensional embedding fit to predict `p`'s actions (behaviour cloning residual over `π`). Use it only for retrieval ("players who play like you"), never for rating.

### 3.4 Implications

- Riot prohibits MMR/ELO-style alternative rankings. `mean_gap` must not be presented as a single score or leaderboard. Show it per family, as "where your choices cost you", with the moments attached.
- A meaningful profile needs 20–50 games. That number determines how much match history we fetch per user, which hits the API rate budget.
- Team credit: a gap is computed for the player's own action, but its outcome depends on teammates. Pooling over many games averages teammate quality out; a single-game rating does not. The UI must not present single-game ratings as verdicts.

## 4. Decision families

Each family is defined by: decision points, action space, inputs, label, horizon, data sufficiency.

Timeline facts this depends on (checked against `example/ex_timeline`): 15 event types; `ITEM_PURCHASED/SOLD/DESTROYED/UNDO`, `SKILL_LEVEL_UP`, `WARD_PLACED/KILL` (no position), `CHAMPION_KILL` (with position), objectives and buildings. **There is no recall event and no ability-cast event.** Per-minute participant frames carry position, gold, XP, CS, and full `championStats` including current health and power (mana/energy).

### 4.1 Itemisation (first; timeline is sufficient)

- **Decision point:** each *shop visit*: a cluster of `ITEM_PURCHASED` events by `p` within 30 s. Undo and sell events are applied to reconstruct the final basket.
- **Action space:** the **next completed legendary item** (or boots tier), restricted to items that champion+role completed at least 1% of the time in that patch. Typically 6–15 options. Component order is out of scope for v1.
- **Inputs:** own champion, role, current inventory, gold at visit, minute, all 10 players' items and `championStats` (so the model can see enemy armor/MR and damage profile), gold difference, objectives.
- **Label:** the legendary that `p` completed next.
- **Horizon:** from the moment the chosen item completes, `H` = 4 min. Implication: the "best" item is judged at the time it becomes active, which is fair to expensive items but means two players buying the same item at different times get different counterfactual windows.
- **Unsaid:** item choice is heavily patch-dependent. Models are trained per patch window (current patch plus one prior), and old-patch data is used only for pretraining. Item IDs that change meaning across patches must be remapped.

### 4.2 Recall timing (second; timeline is partly sufficient)

- **Decision point:** every minute anchor where `p` is alive and not at base.
- **Action space:** `{recall within the next 60 s, stay}`. Binary, framed as a hazard.
- **Label (inferred, not observed):** a recall is inferred when `p` makes a purchase outside the window from their own death to 30 s after they respawn (players shop while dead), and after the opening purchases, or when `p`'s next frame position is in the fountain without a death. Recalls with no purchase and no frame landing at base are **invisible**, which biases the label towards "stay". Measure this miss rate on a sample with replay data before trusting the family.
- **Deaths before a recall:** only a player who lives long enough can recall, so counting every death as "stay" makes staying look worse than it is. Treat recall and death as two competing events with their exact times. A simpler version counts a death as "recall" as often as that player would have recalled in the rest of the minute.
- **Inputs:** current gold, health and power, items affordable, position, positions of all players, minute, objective respawn timers (derived from `ELITE_MONSTER_KILL`), tower state.
- **Horizon:** `H` = 3 min.
- **Data gap:** wave state is what coaches judge recall by, and the timeline only has cumulative CS. Without replay data the model can learn "recall when gold and HP say so" but not "recall on a crashed wave". State this limitation in any lesson this family produces.

### 4.3 Per-minute map zone (third; timeline is coarse)

- **Zones:** 19 zones: each lane split into own side, river, enemy side (9); four jungle quadrants; two river halves; dragon pit; baron pit; own base; enemy base area.
- **Decision point:** every minute anchor.
- **Action space:** the zone `p` occupies at the next anchor (`t+1`).
- **Inputs:** all players' positions, health, power, levels, gold, items, objective timers, structures.
- **Horizon:** `H` = 2 min, counted from `t+1`. `Q` takes the board at `t+1` instead of `t`, without `p`'s own position, which is the action. Where `p` stands at `t+1` is partly the result of the minute before: winning a fight leaves a player deep in enemy territory, and dying leaves them at base. Scoring from `t` would mostly reward having already won. Unsaid consequence: the rating covers being in a zone, not the risk of getting there.
- **What "position at the next anchor" means:** one sample per minute, not where `p` spent the minute. A player who walked bot and back is labelled by where they were at the tick. Rating this family on timeline data rates *snapshot destinations*, not rotations.
- **Fog:** the timeline gives everyone's true position. A model trained on full information recommends moves the player could not have known to make. **Proposal:** train two `Q` models: one with enemy positions masked except where a vision proxy holds (near an allied champion, near a recent ward event or kill), one with full information. The masked one gives the lesson ("what you should have done with what you knew"). The difference between them is the value of information, which can become a separate "vision" insight later. This matches the 2026-11-21 decision that approximate vision is acceptable for training.
- **Credit:** zone value depends heavily on teammates' zones. v1 rates `p`'s zone with teammates' next zones **held at their actual values**. This answers "given what your team did, where should you have been", which is the coachable question, but it means the model never suggests coordinated changes.

### 4.4 Other families, and what data they need

| Family | Timeline enough? | Why |
| --- | --- | --- |
| Skill level order | Yes | `SKILL_LEVEL_UP` is in the timeline. Small action space (3–4), cheap to add next. |
| Objective contest (dragon/herald/baron: contest, concede, trade elsewhere) | Partly | Kill events and frames exist; who was *setting up* is only visible at minute ticks. |
| Ward placement | No | `WARD_PLACED` has no position. Needs replay data. |
| Trading / ability usage / cooldown windows | No | No ability-cast events. Needs replay data. |
| Teamfight engage / disengage | No | Fights resolve in seconds between minute frames. Needs replay data. |

Replay-grade data is limited by Riot's 10 replays/hour/account cap (since 2026-10-21) and replays expiring each patch. Those families wait on the desktop-app path or the public decoded dataset for prototyping (see project notes). They are out of scope for this spec beyond this table.

## 5. Success criteria (replaces "top-3 success")

"Top-3 accuracy at predicting the player's action" measured imitation, not good advice: a model that predicts mistakes perfectly scores well. Each family is accepted when all of these hold on held-out games (split by game *and* by player):

1. **`V` is calibrated:** ECE ≤ 0.02 overall and in every 5-minute bucket.
2. **`Q` beats `V` alone:** `Q` predicts `logit V(s_{t+H})` with lower error than a state-only baseline. If the action adds nothing, the family has nothing to teach.
3. **Following `a_best` is associated with better outcomes:** doubly robust off-policy estimate of the value of "always play `a_best`" exceeds the logged policy's value, with a 90% interval above zero.
4. **Rank sanity:** mean gap decreases monotonically across rank cohorts, with every cohort rated by one shared `Q` for this check only. The cohort-conditioned `Q` of section 2.3 can't show it, because each cohort is then compared with its own best. If Master+ players lose as much value per decision as Silver players on the shared yardstick, the model is measuring noise.
5. **Stability:** the same moment's gap, across ensemble members trained on different bootstrap samples, has a rank correlation ≥ 0.7.
6. **Puzzle yield and human check:** the share of decisions passing the puzzle filter (2.5) is reported, and Nyx reviews 50 sampled puzzles per family. At least 35 must read as "yes, that's clearly the better move".

Criterion 6 is the real bar; 1–5 exist so we do not waste Nyx's time on puzzles from a broken model.

## 6. Open decisions for Nyx

1. **Gap unit:** log-odds as the primary unit (proposed), or raw win probability?
2. **Cohort conditioning:** rate a Silver player against Silver play (proposed), or always against high-elo play? The second is simpler and closer to "true optimal", but gives advice low-elo opponents may not punish.
3. **Fog in map zone:** two-model approach (proposed), or full information only?
4. **Corpus rebalancing** before any family is trained. Today's corpus cannot support non-Master cohorts.

## 7. Build order

1. Calibrated `V` on the existing private corpus (CPU-feasible; small GBDT or MLP).
2. Itemisation `π` and `Q`, evaluated against section 5.
3. Recall label inference with miss-rate audit, then recall `Q`.
4. Map zone with fog masking.
5. Player profile posterior (section 3), once at least two families pass.
