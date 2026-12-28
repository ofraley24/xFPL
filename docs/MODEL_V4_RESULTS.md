# Model v4 research: results (built for review 2026-12-25, not live; see docs/MODEL_V4.md)

Design frozen beforehand: docs/MODEL_V4_PLAN.md. Code: analysis/research/91-103. 2026-27 not used. Run 2026-12-24/25.
Players owned by 1% or more, gameweek totals, points MSE against **v3 as built** (flags 24 h before the deadline); negative is better.

| | 2021-22..2024-25 | 2025-26 (one run) |
|---|---|---|
| v2 | +0.105 | +0.084 |
| v3 with late flags only | -0.075 (-0.097, -0.057) | -0.082 (-0.136, -0.034) |
| **v4 (frozen design)** | **-0.125 (-0.156, -0.098)**, 4/4 seasons | **-0.136 (-0.191, -0.082) pass** |
| v4 with day-old information (no late run) | -0.046 (-0.070, -0.023), 4/4 | -0.082 (-0.118, -0.048), scored after the confirmation |

RMSE: v2 3.054, v3 3.037, v4 3.016 (development); 3.026, 3.012, 2.990 (2025-26). Availability log loss 2025-26: v3 0.3897, late flags 0.3642, v4 0.3538.

## What helped (availability log loss, owned by 1% or more, 2021-22 / 22-23 / 23-24 / 24-25)
| step | |
|---|---|
| v3 inputs, flags 24 h out | 0.5302 / 0.4938 / 0.4840 / 0.4778 |
| last snapshot (about 4.5 h out) | 0.5108 / 0.4734 / 0.4350 / 0.4554 |
| + injury history + transfers | 0.5086 / 0.4689 / 0.4286 / 0.4516 |
| + one goalkeeper per team, recency weights | 0.5056 / 0.4672 / 0.4265 / 0.4500 |
| + squad network told who is out | 0.5002 / 0.4647 / 0.4204 / 0.4447 |

About 2,500 player flags changed in the last day over four seasons.

## New data
- **Randdalf/fplcache** (GitHub, The Unlicense): FPL's player list four times a day since April 2021; every gameweek of 2021-22..2025-26 covered. In data/raw/fplcache.
  It also contains 2026-27, which 91 refuses to read.
- **Line-ups of all leagues** in the CC0 Transfermarkt-derived dataset already held: 142,353 team matches, 9,655 of them Premier League.

## What did not help
- **A second-stage model on the points model's errors** (match, ownership, transfers, price, FPL's forecast, form, set-piece orders): MSE -0.002 to +0.012, none
  reliable. Every one of those inputs correlates below 0.021 with the remaining error of likely starters.
- Doubtful, returning, heavily sold or bought starters: no reliable gap between predicted and actual points. First penalty takers +0.22 (se 0.10) and first corner takers +0.16
  (se 0.10) are slightly under-predicted; worth under 0.005 MSE.
- Closing odds instead of the odds used: at most 0.012 MSE for starters, fitted in sample.
- More tree-model variants (CatBoost blend, flag seasons only, weights on owned players): within 0.001.

## Line-up accuracy
Share of our predicted eleven who start, 2021-22..2024-25: 0.82-0.84 (v3), 0.82-0.85 (late flags and history, before the network).
Self-reported by others, not comparable seasons: Sportmonks human-curated about 84%, statz.ai 87%, FPL Cheat Sheet 87%, FPL Meerkat 88-89%.
No source of past predicted line-ups with terms that allow this use was found (Sportmonks: EUR 199 a month on top of a plan, no stated history, storage prohibited without consent).

## FPL Bench rules, 167 past gameweeks
v4 has not been scored on 2026-27. Ranks are projections: our published v1 scores for 7 gameweeks plus the backtest gain. They assume other sites stand still.
| | v1 | v3 | v4, late | v4, day-old |
|---|---|---|---|---|
| RMSE | 2.964 | 2.937 | 2.917 | 2.928 |
| projected rank of 22 (90%) | 16 | 13 (2-16) | 5 (1-15) | 8 (1-16) |
| MAE, projected rank of 22 | 10 | 2 (1-11) | 1 (1-7) | 2 (1-11) |
| NDCG@15, projected rank of 22 | 17 | 16 (7-20) | 15 (5-20) | 15 (5-20) |
| Free Hit points a week | 67.2 | 69.3 | 69.2 | 70.1 |

Picking the very top scorers does not improve reliably over v3. FPL Bench collects "within 24 hours" of the deadline and does not state when, so the late gain counts there only
if they collect after our late run.

## Checks
- Corrupting every line-up from a date on changed none of the network's inputs for 890 earlier Premier League matches (2 dates).
- The network never sees a revealed absentee in a test match: real flags or "unknown" only. Networks are trained only on matches before 1 July of the test season.
- Flags come from snapshots at least 90 minutes before the deadline.
- As in v3, the date of a club's next cup match comes from the final fixture list.

## Before it could run
- Live inputs: network inputs rebuilt from the live feed (v3 lost about 0.01 MSE from this; not measured for the network); current-season flag history from fplcache and our own snapshots.
- The network has to run without PyTorch in the pinned environment (plain numpy).
- A forecast has to be made a few hours before the deadline, with the laptop on, or in the cloud job. The current refresh publishes only after the previous gameweek.
- Then review beside v2 and v3, the owner's decision and a dated amendment.
Research packages (PyTorch, LightGBM, CatBoost) are in C:\xfpl\research-venv, separate from the pinned environment.
