# Can the goals model beat the exchange scorer price? Test plan

Written 2026-12-27, **before any Betfair price was compared with the model or with results by either party to this plan**. Data: `BETFAIR_DATA.md`.
A change after a step has run goes in the log at the end, with its date and reason.

## What was already known when this was written
- Against US bookmakers' scorer prices 24 h before the deadline, the model ranked starters the same and lost money in both seasons (`OUTSIDE_DATA_RESULTS.md`).
- An archived project (`archive/betting`) studied Betfair scorer prices on earlier seasons and a different model. It found a favourite-longshot bias, and a hint
  of model value at odds under 5. So odds bands are reported here, but none is chosen as the test.
- 2024-25 helped to shape v2, so the model may look slightly too good there. 2025-26 has been scored by v1-v4, so it is a check, not an untouched season.

## Definitions
- **Rows**: outfield players who started and have a price. **Decision time**: 30 minutes before the scheduled kick-off.
- **Outcome**: scored at least one goal, own goals excluded (as Betfair settles).
- **Model**: P = 1 - exp(-expected goals given a start). **Price**: 1 / last traded price at or before the decision time.
- **Score**: log-likelihood in nats, summed over rows. Intervals: 95%, 4,000 bootstrap resamples of whole gameweeks.
- **Market alone** (the benchmark to beat): logistic regression of the outcome on logit(price). This removes the longshot bias, which needs no model.
- **Blend**: the same with logit(model) added. Its coefficient is the model's weight.
- Fits scored on their own season leave out the gameweek being scored.

## Seasons
| Season | Use |
|---|---|
| 2024-25 | Develop: every choice is made here (adjustments that need no Betfair price may also use 2020-21 to 2023-24) |
| 2025-26 | One run of the final blend, coefficients fixed from 2024-25 |
| 2026-27 | Last. Not scored until step 5, by the downloads or the recordings |

## Steps
**1. Baseline, 2024-25.** Descriptive, no pass mark. A = `v2` (pi-ratings and v2's team rates), B = `v2_odds` (bookmaker odds before the deadline).
Reports: log-likelihood of A, B, price, market alone and the blends; the model's weight; calibration; the price at 60, 30 and 5 minutes; subgroups by odds,
position and age of the price. Subgroups are for diagnosis only. Starters without a price are scored apart, model only.

**2. Line-up adjustments**, in this order, each kept only if it raises the model's own log-likelihood with an interval above zero:
C, team goals from Betfair at 30 minutes, no refit (kept if better than B on 2024-25; support from closing odds in earlier seasons); D, as C but trained on closing odds,
only if C's team goals are miscalibrated by more than 3%; then sharing the team's goals across the XI, penalty taker on the pitch or not, and minutes given the bench.
If C is better but its interval includes zero it is still used, because its input is known to be the better one; that is the only exception.

**3. Main test, 2025-26, one run.** The best version from step 2. Passes if the blend's log-likelihood exceeds the market alone's and the interval is above zero.
If the model's weight on 2024-25 is not above zero, the study stops before this step.

**4. Profit, 2025-26, only if step 3 passes.** Back or lay when the blend's expected return after commission is over 3% of the amount at risk. One unit at risk per bet,
2 ticks worse than the last trade (1 and 3 also shown), 5% commission on each market's net winnings. Passes if the return is above zero **and** above that of
the same rule driven by the market alone. Last traded prices cannot prove a bet was available, so a pass only justifies step 5.

**5. Live, 2026-27.** Step 3's test on the season so far, then steps 3 and 4 on recorded back and lay prices, at sizes actually offered. At least 100 recorded matches.
Whether to bet is the owner's decision; nothing here places a bet.

## Log
- 2026-12-27, before step 2 ran. Detail of C: `v2_odds` is predicted for the actual starters with team goals from (i) bookmaker odds before the deadline, (ii) Betfair at
  30 minutes, (iii) bookmaker closing odds, same random numbers in all three. Test: (ii) minus (i) on 2024-25, all outfield starters and those priced. Support:
  (iii) minus (i) on 2020-21 to 2024-25. D's 3% rule is read on closing odds over those five seasons, because one season's goals have a 3% standard error.
- 2026-12-27, after C and before any of the next three was scored. **C is not kept** (2024-25: -0.2, -3.4 to +2.9 against B). **D is not run** (closing odds: actual/expected
  team goals 1.005 over five seasons). B stays the base. Designs of the other three, one attempt each, no variants:
  - *Common.* Fitted on earlier seasons only; 2020-21 trains, 2021-22 to 2024-25 are scored together, all outfield starters, whole gameweeks resampled. Kept if the
    interval of the gain in log-likelihood is above zero. Each is tried on top of those kept before it. "Late team goals" = Betfair at 30 minutes in 2024-25, closing odds before.
  - *S, sharing the team's goals across the XI.* g' = g x exp(w z), z = log(late team goals / sum of g over the starting outfield players) minus its g-weighted mean in the
    training seasons, so the overall level cannot move (the level factor is what broke the December attempts). One weight w, Poisson fit.
  - *P, penalties given the XI.* The penalty part of g is replaced by R x pi. R = rho x late team goals, rho = penalty goals by starting outfield players per team goal expected.
    pi = who among the starting outfield players takes it: conditional logit on penalties taken since 2016-17, on the logs of (penalties taken in 180 and in 540 days + 0.1),
    price, midfielder, forward.
  - *M, minutes given the bench.* Minutes regressed on the model's expected minutes, the number of same-position players on the bench, the log price of the dearest of them
    relative to the starter's, and the number of midfielders and forwards on the bench; g' = g x (fitted / model minutes). Bench from the Transfermarkt line-ups.
    These stop in May 2026, so if M is kept, live use needs another source of benches.
- 2026-12-27, after step 2. By the rule the version for step 3 is B + S + P + M. It adds less to the price than B in 2024-25, the only development season with prices
  (`BETFAIR_RESULTS.md`). Nothing is changed yet. Proposed to the owner: get scorer prices for 2020-21 to 2023-24 and choose between B and B + S + P + M on them, before step 3.
- 2026-12-27, scorer prices for 2020-21 to 2023-24 received, **before any was compared with the model**. Rule for the version used in step 3:
  - Candidates: B, and B + S + P + M ("adjusted"), exactly as they stand in `adjusted_dev.parquet`. No third option.
  - Scored seasons: 2021-22 to 2024-25, where both exist out of sample. Priced outfield starters, 30 minutes out. Every fit (market alone, blend) leaves out the season it scores.
  - **The version with the higher blend log-likelihood over the four seasons goes to step 3.** The difference is reported with its interval, and for the three new seasons
    alone, because 2024-25 raised the question.
  - The stop rule is read again on all four seasons: if the chosen version's weight in the blend is not above zero (95%), the study stops before step 3.
  - Step 3's coefficients are then fitted on these four seasons together, in place of 2024-25 alone. More seasons, same test.
  - These seasons also shaped v2, so its level here may flatter the model. 2025-26 stays the check.
- 2026-12-27: version for step 3 chosen by the rule above: **adjusted**. Step 3 not run: at the measured gain it has about a 1 in 5 chance of passing on 2025-26 alone.
  Proposed to the owner: first run step 4's betting rule on the four development seasons, to see whether a gain this small survives commission and 2 ticks.
- 2026-12-27, before any betting result was computed. Owner's decision: commission **2%** (Betfair's Basic package) is the main case, 5% is shown beside it; this replaces 5% in
  step 4. Betting simulation on the development seasons 2021-22 to 2024-25, ahead of step 3:
  - Probabilities: the adjusted blend, each season predicted from the other three. Control: the market alone, treated the same way.
  - Price got: last trade at 30 minutes, 2 ticks worse on Betfair's price ladder (lower to back, higher to lay). 0, 1 and 3 ticks also shown.
  - Bet when the expected return after commission is over 3% of the amount at risk. One unit at risk per bet (back: the stake; lay: the liability). Back and lay pooled.
  - Commission on each match's net winnings over all its bets. Return = profit / total at risk. Intervals resample gameweeks.
  - **Main case: blend, 2%, 2 ticks. If its return is not above zero the study stops here.** If above zero but not above the control's, the model adds nothing to a
    longshot rule and that is what is reported. Everything else (sides, odds, seasons, price age) is diagnosis.
- 2026-12-27: **study stopped** by the main-case rule (-3.9%). Steps 3-5 not run; 2025-26 and 2026-27 were never scored here.

## Round 2 (reopened 2026-12-27 by the owner's decision: "try everything to make this model profitable")
Written before any round 2 result. The first round's result stands: -3.9%, stopped. Round 2 looks for **new information**, not new thresholds on the old bets.
- Seasons: 2021-22 to 2024-25 only, which have now been used many times, so anything found here is a candidate, not evidence of profit. 2025-26 is scored once, at the end, with
  everything fixed. 2026-27 (own recordings of real back and lay prices) comes last.
- A. *Price moves.* Does the model predict the move from the price at t to the last price before kick-off, given the prices at t and earlier? The earlier prices are there because a
  single last trade bounces between back and lay, which looks like a predictable move. Placebo: model shuffled within match.
- B. *When.* Gain of the blend over the price alone at 60, 45, 30, 15, 5 and 0 minutes, on the same starters.
- C. *Signals given price and model*, each added alone at 30 minutes: scorer price move since 60 and 45; team goals implied by match odds against the sum over the team's scorer
  prices; move in team goals since 60; both of those times the age of the scorer's price; average of the last trades in place of the single last one.
- Keep a signal if its gain over the blend has a **99%** interval above zero (about ten looks) and it helps in at least 3 of 4 seasons.
- The betting rule of round 1 (2% commission, 2 ticks, over 3% expected) is not re-tuned. False prices: a price more than 3 times away, in odds, from the median of the player's
  trades in the last 90 minutes is dropped, on both sides, before scoring.
- Every candidate tried is listed in the results, kept or not.
- 2026-12-27, after A and B, before D. A is strongly positive (z 53 from 60 minutes) but has two faults: the model's team goals came from **closing** odds, and the price at t can be an
  old trade that nobody could still get. Match odds by minute exist for 2024-25 only, so C uses the pre-match odds in the model for team goals and drops "move in team goals".
- D. *Betting on the first trade after the decision.* Fixed before the run:
  - Model with team goals from pre-match odds only (`lam_pre`), real XI. Decide at 55 minutes (line-ups are out at 60, or 75), from the last price by then and the one at 90 if any.
  - Fair price = predicted last price before kick-off, turned into a chance of scoring with the closing price's own calibration; both fitted on the other three seasons.
  - Bet if the expected return at the decision price, 2 ticks worse, is over 3% after 2% commission. **The price got is the first trade 1 to 15 minutes later, 2 ticks worse**,
    taken whatever it is. No later trade, no bet.
  - Main measure: return expected at the closing price (far less luck than goals). Second: the real return. Placebo: model shuffled within team. Control: no model.
  - Diagnosis: 45 and 30 minutes, 0 and 1 ticks, seasons, sides. **Go on only if both the main measure and the real return are above zero.** Volume is unknown and must come from 2026-27.
- 2026-12-27, after D (closing-price return -0.6%, real -0.2%: does not go on), before E. The speed table shows the price still moves towards the model hours before line-ups, but only for
  players who turned out to start. E. *Betting before the line-ups*, with nothing known later:
  - All listed outfield players, whether or not they started. Void if he did not play (Betfair result REMOVED). Decide at 240 minutes; price got = first trade in the next 150 minutes, 2 ticks worse.
  - Model: share of team goals = mean over his last 5 starts **before** this match (adjusted rates, any earlier season), times team goals from pre-match odds; chances of starting and of coming
    on from v4's day-before version (`lab24`). Everything fitted without the season being scored.
  - Fair price, 3% rule, commission, main and second measures, controls: as D. Go on only if both measures are above zero.
- 2026-12-27, after E (closing-price return +0.8% but real -2.4%, and the control without the model gets the same +0.9%: does not go on), before F. F. *Offering a price and waiting.*
  - Model, fair price, 55 minutes and data as D. For each starter, offer to back at the lowest ladder price, and to lay at the highest, whose expected return after 2% commission is at least 3%.
  - An offer counts as matched only if a trade 1 to 50 minutes later goes **beyond** it (strictly better than our price), at our price. No ticks added: we set the price.
  - Offers are not updated, so being matched because news went against us is included. Measures, controls and rule as D: go on only if both are above zero.
- 2026-12-27: F does not go on. No candidate goes to 2025-26. Lead for a new, fixed test on the recordings of 2026-27: lays only, after the line-ups, at the real lay price and size (`BETFAIR_RESULTS.md`, round 2).
- 2026-12-27, owner's question: do odds bands or player types matter? Before the run: bets of D (55 minutes, first later trade), lays and backs apart, at 1 tick (more bets) and 2 ticks.
  Groups: odds, position, penalty taker, team goals expected, home or away, share of team goals, size of the disagreement with the price. Measure: return at the closing price, real return beside it.
  A group is only believed if choosing groups on three seasons (those above zero there, at least 40 bets) beats taking all lays in the fourth, over the four turns.
- 2026-12-27, groups: short prices and the players with a large share of their team's goals are where lays lose; backs lose at the closing price in every group with enough bets but
  one (2.5-3.5, about zero). Odds of 2.5 or more was chosen by every turn of the leave-one-season-out test, so it enters the rule. Nothing finer does.

## Paper test on 2026-27 (rule fixed 2026-12-27, before any recording exists). No bets are placed.
- Script `analysis/research/130_betfair_paper.py`; numbers frozen in `analysis/research/betfair_paper_rule.json`, fitted once on 2020-21 to 2024-25. Neither changes before the verdict.
- **Chance of scoring.** Expected goals given a start from the last v4 (else v3) forecast made before the deadline, over the eleven who really started, moved towards the team's expected
  goals (adjustment S only; P and M add nothing here and need more inputs). Then the predicted last price from the model and the last traded price, and the closing price's own calibration.
- **Decision** at the first capture from 55 to 50 minutes before kick-off. Lay if the last traded price is 2.5 or more and the expected return at the best lay price on offer is at least
  3% of the liability after 2% commission. Outfield starters only.
- **Bet** at the next capture (up to 3 minutes later), at the best lay price then, whatever it is, if at least 10 pounds is offered there. One unit of liability.
- **Main measure:** return expected at the last price before kick-off, calibrated. Second: real return, commission on each match's net winnings. Control: same rule without the model.
- Also shown, not judged: only taking the price if it is no worse than at the decision; money on offer; price moves.
- **One verdict**, after the last gameweek of 2026-27 or at 150 bets, whichever is first, provided there are at least 40: passes if the main measure's 95% interval (gameweeks resampled) is
  above zero and beats the control. Earlier looks are for faults only. Expected: about 70 bets from GW18 on, if the past rate holds.
- Pass -> 2025-26 is scored once with the same numbers. Fail -> the lead is dropped.
- 2026-12-27, **rule changed by the owner's decision, before any recording exists** (none in `data/raw/betfair/live`). Reason: big gaps between model and market are often a blind spot of the model.
  The first rule asked for 3% or more after blending with the price, which picked bets with a median raw model edge of 10%. Now, replacing the points above where they differ:
  - **Edge** = expected return of the lay at the price on offer, after 2% commission, from the model's own chance of scoring (adjustment S), not blended with the price. **Bet if it is 3% to 6%.**
  - Unchanged: decision at 55 to 50 minutes, last traded price 2.5 or more, bet at the next capture at the price then, 10 pounds on offer, lays only, one unit of liability, 2% commission.
  - Control: every outfield starter at 2.5 or more laid in the same way. Shown beside it, not judged: raw edge over 6% (the blind-spot question), and the first rule.
  - **One verdict after the last gameweek of 2026-27**, with at least 100 bets: passes if the return at the closing price has a 95% interval above zero and is higher than the control's.
    Then 2025-26 once. Past rate: about 450 bets a season, so about 240 from GW18.
- 2026-12-27, **band widened to 3% to 9% by the owner's decision**, still before any recording exists. Everything else in the changed rule stands; lays with a model edge over 9% are now the
  group shown beside it. Past rate: about 600 bets a season, so about 320 from GW18. This is the last band: a further change after the first recording would need a new test on new matches.
- 2026-12-27, owner's request, before any recording: the paper test also **logs every selection**, to see what can really be bet. The judged rule (lays, 2.5 or more, edge 3-9%) is unchanged.
  - `data/research/betfair/paper_all.parquet`: every listed player, back and lay, at 55, 45, 30, 15 and 5 minutes: price offered, price and money one capture later, gap between back and lay in
    ticks, lay above the last trade, model edge (starters only), money that could be matched at once at an edge of 3% or more (best three prices), return at the closing price, real return.
  - Commission is taken bet by bet there. No filter on edge, odds or money.
  - Its tables describe; they do not judge. With this many groups some will look good by luck, so anything found there is a new idea that needs matches played after it is written down.
