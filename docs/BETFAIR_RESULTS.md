# Goals model against the exchange scorer price: results

Plan: `BETFAIR_PLAN.md` (SHA-256 at the run: 15a8ce6f46d5a086). Data: `BETFAIR_DATA.md`. **Stopped after the betting simulation** (end of this file). Steps 3-5 have not been run; 2025-26 and 2026-27 have not been scored.

## Step 1: baseline, 2024-25 (run 2026-12-27)
Script `analysis/research/111_betfair_baseline.py`, output `data/research/betfair/baseline.log`.
6,448 outfield starters with a price 30 minutes out, 794 scorers. A = v2 (ratings), B = `v2_odds` (bookmaker odds before the deadline).

| Log-likelihood against the market alone, nats | Difference (95%) |
|---|---|
| raw price | -4.0 (-11.3, +3.2) |
| A | +6.0 (-6.5, +19.3) |
| B | +5.8 (-6.9, +19.3) |
| blend of price and A | **+8.1 (+0.6, +16.0)** |
| blend of price and B | +7.4 (-1.0, +16.1) |

- The model's weight in the blend is 0.66 (0.38, 0.95) for A and 0.65 (0.34, 1.00) for B; the price's is 0.45. The stop rule (weight not above zero) is not met.
- The model alone is level with the price: slightly better, not significantly. The two rank starters alike (Spearman 0.95).
- A and B are the same here (B minus A -0.2, -4.3 to +3.8).
- Expected scorers: price 867, A 799, B 798, actual 794. Prices are too short on defenders (146 expected, 112 scored) and at odds over 12 (152 expected, 117 scored).
- The market gets better towards kick-off: the price at 60 minutes is 4.8 nats worse than at 30 (-10.9, +1.6), at 5 minutes 1.0 better (-3.5, +5.9).
- Where the model is 20-50% or so above the market (1,268 players): 121 scored, market 91, model B 124. Where it is far above (264): 19 scored, market 12, model 23.
- 1,076 starters had no price: 49 scored, the model expected 67.

## Checks added after seeing step 1
Script `112_betfair_baseline_checks.py`, output `baseline_checks.log`. Post hoc: they can weaken the result, not strengthen it.

| Check (model A) | Model's weight (95%) | Blend gain (95%) |
|---|---|---|
| price at 5 minutes, model unchanged | 0.57 (0.26, 0.86) | +5.4 (-1.4, +12.3) |
| players with 5+ trades from 60 to 30 min: median trade in place of the last | 1.30 (0.66, 1.95) | +8.7 (-1.3, +18.9) |
| model shuffled between players of the same match and position | 0.07 (-0.02, 0.17) | -0.1 (-3.2, +2.9) |
| gameweeks 1-19 | 0.44 (0.14, 0.82) | +1.4 (-1.5, +4.2) |
| gameweeks 20-38 | 0.86 (0.41, 1.35) | +6.4 (-2.2, +14.4) |

- Noise in the last traded price does not explain the weight, and the shuffled model has none.
- No leak: `50_leak.py` for 2024-25 GW12 and GW28, no feature of the gameweek changes when every later result is corrupted.

## Reading (superseded in part: see the four-season choice below)
- Encouraging, not proof. 2024-25 helped to shape v2, and the blend's interval only just excludes zero (A) or includes it (B).
- If the true gain is what was measured, one season gives step 3 only about an even chance of passing. Step 2 has to add to it.
- Nothing here is a profit: no commission, spread or availability is counted.

## Step 2: line-up adjustments (run 2026-12-27, to 2024-25 only)
Designs were fixed in the plan's log before each was scored. Scripts `113`-`115`, logs `adj_c.log`, `adj_lineup.log` in `data/research/betfair/`. Gains are in the model's own
log-likelihood, all outfield starters. S, P and M are scored on 2021-22 to 2024-25 (30,400 starters), fitted on earlier seasons only.

| Adjustment | Gain (95%) | By season 21-22, 22-23, 23-24, 24-25 | Decision |
|---|---|---|---|
| C: team goals from Betfair at 30 minutes, 2024-25 | -0.2 (-3.4, +2.9) | | not kept |
| D: refit on closing odds | not run: team goals are calibrated (actual/expected 1.005) | | |
| S: share the team's goals across the XI | **+17.9 (+3.1, +33.2)** | +6.1, +8.5, +9.1, **-5.7** | kept |
| P: penalties given the XI, on top of S | **+9.9 (+3.2, +16.7)** | +4.1, +4.5, +0.1, +1.2 | kept |
| M: minutes given the bench, on top of P | +1.1 (+0.05, +2.1) | +0.2, +0.2, +0.1, +0.6 | kept by the rule, barely |
| All three | **+28.9 (+12.7, +45.2)** | +10.4, +13.2, +9.3, **-4.0** | |

- Closing odds do predict team goals better than pre-deadline odds (+16.1, +7.3 to +24.9, five seasons), but that barely reaches the players (+2.5, -4.4 to +9.3).
- S works because the base model ignores who else is on the pitch: with a strong XI for the team's total it expected too many goals (scored/expected 0.90), with a weak
  one too few (1.18). After S these are 1.03 and 0.98. The weight is close to 1: the team's total should be shared out almost fully.
- P puts 0.53-0.65 of the probability on the player who took the penalty. Penalty goals alone: +55.7 (+33.6, +78.5).
- M does not improve the minutes forecast itself (RMSE 12.13 to 12.14).

## The open question: what the adjustments do next to the price
2024-25 is the only development season with prices. There (6,507 priced starters):

| Version | Model alone minus market alone | Blend minus market alone |
|---|---|---|
| base (B) | +7.8 (-4.2, +21.3) | +9.1 (+1.3, +17.8) |
| base + S + P + M | +2.6 (-7.7, +13.7) | +4.5 (-0.9, +10.1) |

Checks added after seeing this (`116_betfair_adj_checks.py`): the adjusted blend is 4.6 lower than the base blend (-9.4, +0.2). S alone is 5.1 lower (-9.9, -0.3).
S with pre-deadline team goals also gains over four seasons (+13.1, +0.9 to +25.5) and also loses in 2024-25 (-4.6), so the cause is the sharing and not the late odds.

Two readings, which these data cannot separate:
1. 2024-25 is an unlucky season for a correct adjustment. It helped in each of the three others.
2. The market already does this sharing (the adjusted model is closer to the price, correlation 0.960 against 0.954), so it makes the model better and less useful next to a price.

Choosing the version on 2024-25 alone would be choosing on one season's noise. Scorer prices for 2020-21 to 2023-24 would settle it before 2025-26 is used. **Step 3 is on hold.**

## Choice of version on four seasons (run 2026-12-27)
Rule fixed in the plan's log before the new prices were scored. Script `117_betfair_choose.py`, log `choose.log`. 25,882 priced starters, 3,094 scorers, 2021-22 to 2024-25;
every fit leaves out the season it scores. Log-likelihood minus the market alone:

| | Four seasons (95%) | 21-22, 22-23, 23-24, 24-25 | Three new seasons (95%) |
|---|---|---|---|
| raw price | -15.0 (-26.1, -4.1) | -1.6, -5.8, -1.5, -6.2 | -8.8 (-18.6, +0.7) |
| B alone | **-34.5 (-65.5, -3.0)** | -14.3, -11.5, -15.1, +6.3 | -40.8 (-69.0, -12.2) |
| adjusted alone | -12.5 (-39.6, +17.2) | -5.2, -3.0, -5.3, +1.1 | -13.6 (-39.5, +13.5) |
| blend with B | +9.0 (-2.7, +21.1) | +0.2, +1.9, +1.1, +5.7 | +3.3 (-7.9, +15.0) |
| **blend with adjusted** | **+14.8 (+2.0, +28.9)** | +2.7, +4.2, +3.1, +4.8 | +10.0 (-2.2, +23.5) |
| blend adjusted minus blend B | +5.8 (-0.4, +12.1) | +2.5, +2.3, +2.0, -1.0 | +6.8 (+1.2, +12.4) |

- **Chosen for step 3: adjusted** (B + S + P + M). Its weight in the blend is 0.44 (0.27, 0.60), the price's 0.61, so the stop rule is not met.
- **This corrects step 1.** 2024-25 was the model's best season by far. Over four seasons the base model alone is clearly worse than the price. The value is in the blend.
- The market alone still has a longshot bias: raw prices expected 3,342 scorers, 3,094 scored, most of the excess on defenders and at odds over 8.
- The gain is steady but small: about 3.7 nats a season on 6,500 starters.
- **Step 3 is short of power.** If the true gain is this size, one season shows an interval above zero only about 1 time in 5. A failure on 2025-26 would say little.
- 4,518 starters had no price at 30 minutes: 308 scored, B expected 314.

## Betting simulation, 2021-22 to 2024-25 (run 2026-12-27): STOP
Rules fixed in the plan's log before the run. Script `118_betfair_bets.py`, logs `bets.log`, `bets_checks.log`. Adjusted blend, 2% commission, one unit at risk per bet.

| | Bets | Return (95%) | Expected by the blend |
|---|---|---|---|
| **Main case: 2 ticks worse than the last trade** | 1,231 | **-3.9% (-12.8%, +5.9%)** | +5.9% |
| 0 ticks (unrealistic) | 3,236 | +2.5% (-6.7%, +13.3%) | +6.4% |
| 1 tick | 1,989 | -0.3% (-9.1%, +9.4%) | +6.0% |
| 3 ticks | 774 | +3.1% (-8.1%, +15.6%) | +5.8% |
| 5% commission, 2 ticks | 685 | +0.8% (-12.8%, +15.6%) | +6.1% |
| Control: market alone, any setting | 0 | - | the longshot bias alone never clears 3% |

- **The main case is not above zero, so by its rule the study stops.** 2025-26 and 2026-27 were not scored and stay clean.
- By season: +4.2%, -11.3%, +1.4%, -20.7%. Backs -17.4% (-36.4%, +3.1%, 481 bets), lays +4.7% (-3.0%, +16.3%, 750 bets).
- **The lay profit is one false price**: Lyanco, 2022-23 GW14, last trade 1.01 after 46.0. That bet "won" 32.7 units. Without it lays return +0.4% (-3.9%, +4.6%) and
  the main case -6.6% (-14.4%, +1.4%). Other settings include it too, so their positive returns are flattered.
- Check of the accounting with invented outcomes: if the blend were exactly right the rule returns +5.5%, and -3.9% or worse in 2% of runs; if the market alone were exactly
  right it returns -6.1%, and -3.9% or worse in 70%.

## Conclusion
The model holds a little information the 30-minute price lacks (+14.8 nats over four seasons), but too little to pay the cost of trading. Where the blend disagrees enough
to bet, the market was closer to right. A new attempt would need new information, not a new threshold or side picked from these tables.
The line-up adjustments S and P do improve the goals model when the XI is known.

# Round 2 (run 2026-12-27; rules in `BETFAIR_PLAN.md`): nothing passes, one lead
Reopened by the owner. Seasons 2021-22 to 2024-25; 2025-26 and 2026-27 not scored. Scripts `123`-`128`, logs `round2, early, speed, prelineup, offers, lays` .log. 120 false prices dropped.
"At closing price" = return expected if the last price before kick-off, with its own calibration, is right; it has far less luck in it than goals.

**A. The model foresees price moves.** Weight on the model from 60 minutes to the close +0.39 (z 51), from 30 minutes +0.16 (z 26); shuffled model 0.00. Out-of-season correlation with the
move 0.52-0.64 from 60 minutes. A first run used closing odds for team goals (a leak); pre-match odds barely change it. Not all of it can be bet: the last trade can be old.

**B. The edge fades as kick-off nears.** Blend gain over the price: +12.8 nats (+1.3, +23.7) at 60 minutes, +5.2 at 45, +1.3 at 30, about 0 from 15 on (15,379 starters with every price).

**C. Signals at 30 minutes, none kept:** move since 60 (-0.6), move since 45 (+0.1), team goals against the sum of scorer prices (-1.1), the same times price age (-0.9), model gap times price age
(-1.3), average of last trades (+0.2). Move in team goals not tested (match odds by minute only for 2024-25).

| Main case of each test | Bets | At closing price | Real | No model, at closing price |
|---|---|---|---|---|
| D. first trade after 55 min, 2 ticks | 945 | -0.6% (-1.3%, +0.1%) | -0.2% (-9.6%, +10.8%) | -1.1% |
| E. 4 hours out, before line-ups, 2 ticks | 1,010 | +0.8% (+0.1%, +1.4%) | -2.4% (-8.3%, +3.6%) | +0.9% |
| F. offer our price at 55 min and wait | 8,113 | -5.6% (-6.0%, -5.2%) | -1.4% (-7.2%, +4.9%) | -8.0% |

- D: the next trade had already moved our way in 77% of bets. The information is real, the price is gone.
- E: the control does as well, so that gain is not the model's.

**The lead: lays after the line-ups. Found after the fact, not a pass.**
- D, lays only, at closing price: +2.0%, +1.6%, +1.0%, +0.7% at 0, 1, 2, 3 ticks, every interval above zero; no model +0.7% at 0 ticks. Real: +2.8%, +0.7%, -1.2%, +0.4%, every interval includes zero.
- F, lays only: +0.3% (+0.2%, +0.5%) at closing price, +2.6% (+0.5%, +4.7%) real, 3,162 bets; no model -0.3% and +1.5%. So most of the real return is not the model's.
- Backs lose in every main case at closing price (D -4.2%, E -0.2%, F -9.3%).
- **It is small.** D at 2 ticks is about 165 bets a season at 1%: under 2 units a season, a unit being the liability of one bet. At 0 ticks about 7 units.
- Unknown from these files: the price really on offer, the money behind it, and how fast it goes. Only the recordings of 2026-27 can answer.

# Do odds bands or player types matter? (2026-12-27, script `129`, log `groups.log`; seasons 2021-22 to 2024-25)
Bets of D (first trade after 55 minutes), 2 ticks worse, return at the closing price. Returns at 1 tick are higher and rank the groups much the same.

| Lays | Bets | At closing price |
|---|---|---|
| Odds under 2.5 / 2.5-3.5 / 3.5-5 / 5-8 / over 8 | 135 / 203 / 155 / 125 / 43 | -2.0% / +1.5% / +1.8% / +2.0% / +2.1% |
| Forwards / midfielders / defenders | 217 / 407 / 37 | -0.2% / +1.6% / +1.5% |
| Penalty takers / others | 147 / 514 | -0.4% / +1.4% |
| Share of team goals under 8% / 8-16% / 16-25% / over 25% | 190 / 271 / 149 / 51 | +2.4% / +1.4% / -0.3% / -2.5% |

- One pattern seen four ways: the market prices star scorers better than the model does; lays of lesser scorers do better.
- Choosing odds bands on three seasons and scoring the fourth: +1.7% (+1.5%, +2.0%), 485 bets, against +1.0% for all lays; real return +0.7% (-3.9%, +5.5%). Finer choices add nothing clear.
- Backs: no group is above zero at the closing price, bar 2.5-3.5 at about zero. Forwards backed show +55% real on 53 bets while losing 2.9% at the closing price: luck.
- A paper test with the odds rule (2.5 or more) runs on our 2026-27 recordings: rule in `BETFAIR_PLAN.md`, script `130_betfair_paper.py`. Checked by replaying 60 matches of 2024-25 (21 bets, all equal to
  a separate calculation; 2,444 of 2,444 players linked) and by a run on GW16 line-ups with invented prices.

## Size of the edge (2026-12-27, script `131`, log `edge.log`): basis of the changed paper-test rule
Lays at 2.5 or more after the line-ups, 2 ticks worse, 2021-22 to 2024-25, commission bet by bet. Edge from the model alone.

| Model edge | Bets | At closing price | Real |
|---|---|---|---|
| under 0% | 4,687 | -0.4% (-0.5%, -0.3%) | -1.3% |
| 0-3% | 5,441 | +0.3% (+0.2%, +0.4%) | +0.2% |
| **3-6%, the rule** | 1,783 | **+0.8% (+0.6%, +0.9%)** | +1.1% (-1.0%, +3.1%) |
| 6-9% | 617 | +0.6% (+0.3%, +0.9%) | +3.6% (-0.6%, +7.6%) |
| 9-12% | 263 | +1.2% (+0.8%, +1.7%) | -2.2% (-9.6%, +5.5%) |
| 12-20% | 140 | +2.1% (+1.5%, +2.7%) | +3.4% (-6.8%, +12.8%) |

- 3-6% by season: +0.8%, +0.8%, +0.7%, +0.4%. The gain is at odds over 5 (+1.1%, 1,076 bets); at 2.5-5 it is about zero (707 bets).
- Lays with bigger gaps did no worse at the closing price here, so the blind-spot idea is not confirmed for them; over 6% they vary more by season (+1.2%, +1.3%, +0.4%, +0.3%). Backs with a model edge
  over 6% lose 4% to 12% at the closing price, which does fit it. The paper test tracks the over-6% lays beside the rule.
- Backs at 3-6% also lose at the closing price (-4.5% at 2.5-5, -13.0% over 5), so the rule stays lays only.
- The paper script was checked again after the change: replay 84 bets, all equal to a separate calculation; run on GW16 line-ups with invented prices.

**Band set to 3-9%** (owner, 2026-12-27, before any recording). Lays at 2.5 or more, 2021-22 to 2024-25; closing-price calibration fitted on the bettable rows only, so 3-6% reads +0.7% here, +0.8% above.

| Ticks worse | 3-6% | 6-9% | **3-9%** | Real, 3-9% |
|---|---|---|---|---|
| 1 | +1.0% | +0.9% | **+1.0% (+0.9%, +1.1%)**, 2,754 bets | +2.4% (+0.7%, +4.1%) |
| 2 | +0.7% | +0.4% | **+0.6% (+0.5%, +0.7%)**, 2,400 bets | +1.8% (-0.0%, +3.7%) |
| 3 | +0.2% | +0.1% | **+0.2% (+0.1%, +0.3%)**, 2,111 bets | +1.5% (-0.5%, +3.6%) |

By season at 2 ticks: +0.8%, +0.8%, +0.6%, +0.3%. By odds: 2.5-3.5 -0.7%, 3.5-5 +0.5%, 5-8 +1.2%, over 8 +1.2%. About 3.6 units a season at the closing price, against 3.0 for 3-6%.
