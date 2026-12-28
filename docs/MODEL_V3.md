# Model v3 (for review, not live)

> **2026-12-26:** still never published alone, but v4 (live from gameweek 20) runs on top of it. The points under "Before it could go live" were settled for v4: see
> `docs/MODEL_V4.md`.

Built 2026-12-24. v3 = v2 plus three inputs for the **next** gameweek. Later gameweeks are v2's, unchanged.
Going live needs the owner's decision and a dated entry in docs/PROTOCOL_AMENDMENTS.md. v2 still takes over from GW18.

| Change | Source, live | Script |
|---|---|---|
| Starts and minutes in all competitions feed the chance of starting | league: FPL; cups and Europe: FPL-Core-Insights; earlier seasons: Transfermarkt-derived CC0 dataset (to June 2026) | analysis/51_squad_v3.py |
| Injury flags are learned from, not multiplied in (ruled-out players stay at zero, teams rebalanced) | FPL snapshots | analysis/52_forecast_v3.py |
| The match's own odds replace the ratings-based goal rates, with a points model fitted on such odds | football-data.co.uk fixture list, then The Odds API (4 credits a run, 500 free a month) | analysis/52_forecast_v3.py |

## Difference from the design frozen in OUTSIDE_DATA_PLAN.md
Some of its inputs do not exist live, so they are withheld from training too: market values and detailed positions are those known on 1 July of each
season, and matches since a manager change are dropped. This was decided from what is available live, not from scores.

## Evidence (players owned by 1% or more, flags 24 h before the deadline; points MSE against v2, negative is better)
| | 2021-22 to 2024-25 | 2025-26 |
|---|---|---|
| Frozen research design | -0.104 (-0.137, -0.073) | -0.090 (-0.141, -0.036) |
| **v3 as built** | **-0.105 (-0.138, -0.073)** | **-0.084 (-0.132, -0.031)** |
| v3, 2025-26 cups from the live feed | | -0.074 (-0.121, -0.023) |

2025-26 had already been scored for the frozen design, so the last two rows there are repeat looks, not fresh confirmations. The live feed's 2025-26 file lacks
dates for 40 cup matches and has no FA Cup; the 2026-27 file has no undated match. Availability log loss 2025-26: v2 0.4040, v3 0.3897, from the live feed 0.3905.
The production code refitted without 2025-26 gives the research number (0.3897). 2026-27 results are used only as player history before the deadline.

## Safeguards
- Runs v2's own code with three steps replaced; v2's 21 gates apply unchanged, plus four: inputs match the fitted ones, cup line-ups present, regulars have squad
  data, ruled-out players are the same as under the flag rule. Any failure writes nothing.
- Writes only to `data/forecasts_v3`. No file of the live pipeline was changed.
- Without own odds it uses v2's rates and points model (tag `v3_no_own_odds`).

## Review runs
**On since 2026-12-24 (owner approved).** `pipeline/v3_review.py` makes an early forecast, and a final one 26 to 2 hours before the deadline. Turn on with `pipeline/register_v3_review.ps1`, off with `-Unregister`.
GW17 comparison: docs/MODEL_V3_REVIEW.md.

## Before it could go live
- `37_flags_refresh.py` re-applies the old flag multiplier. For v3 it has to be replaced by a full re-run (about 7 minutes).
- `cloud_state.py` must carry `data/models_v3/`, `data/raw/own_odds/` and the Core-Insights copy; `live_model.py` accepts only v1 and v2.
- The method page would need new text.
- Known limits: 31 of 580 players have no earlier squad history; Coventry has none from before this season. Forecasts made several days early use flags the model
  learned at 24 hours. Two runs of v2 or v3 with different random draws differ by about 0.09 points per player-match (up to 0.5) in xP given a start.

## FPL Bench rules (analysis/research/90_bench_v3.py, 2026-12-24)
v3 has not been scored on 2026-27, so its bench rank is a projection: our published 2026-27 scores (v1, 7 gameweeks) plus the mean backtest gain over v1 on 167 gameweeks.

| mean per gameweek | v1 | v2 | v3 | v3 - v1 (95% CI) | projected rank, v1 -> v3 (90% range) |
|---|---|---|---|---|---|
| RMSE | 2.964 | 2.953 | 2.937 | -0.0275 (-0.0332 to -0.0216) | 16 -> 13 of 22 (2-16) |
| MAE | 2.007 | 1.998 | 1.986 | -0.0206 (-0.0256 to -0.0157) | 10 -> 2 of 22 (1-11) |
| NDCG@15 | 0.439 | 0.444 | 0.450 | +0.0102 (+0.0034 to +0.0168) | 17 -> 16 of 22 (7-20) |
| Top-15 accuracy | 0.185 | 0.190 | 0.191 | +0.0064 (-0.0020 to +0.0152) | 20 -> 20 of 22 (7-22) |
| Free Hit points | 67.2 | 67.9 | 69.3 | +2.08 (+0.34 to +3.79) | 16 -> 14 of 23 (2-23) |

Assumes the gain carries over to 2026-27 and that the other sites stand still.
