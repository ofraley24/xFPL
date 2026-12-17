# Penalty-taker reassignment: results

Plan: `docs/PENALTY_TAKER_PLAN.md` (committed 0fcf25b before any run). Script: `analysis/42_penalty_takers.py`.
Outputs: `data/analysis/penalty_takers/` (`rows_<season>.parquet`, `stage1.json`). Run 2026-12-17.

## Stage 1 verdict: STOP (stage 2 not run)
Rows: 37,536 outfield starters, 2020-21..2024-25. The walk-forward gamma was 1 in every fold. c_pen was 1.06-1.26.

| Rule | Result | Pass |
|---|---|---|
| Primary: penalty-attempt log-likelihood, reallocated minus current, 95% CI excludes 0 | -6.46 (-20.99 to +7.45) | no |
| Better in at least 4 of 5 folds | 1 of 5 (2021-22) | no |
| No position or lambda quintile actual/predicted further from 1 by more than 0.03 | worst +0.08 (FWD 1.066 -> 0.915) | no |

| Subgroup: starters' summed attempts | current | reallocated |
|---|---|---|
| main taker started (any h) | 0.87 | 0.88 |
| main taker absent (any h) | 1.46 | 1.08 |
| main taker h >= 0.10, started | 0.84 | 0.95 |
| main taker h >= 0.10, absent | 1.71 | 1.42 |

The subgroups move the right way, but the model is worse overall.

## Why it fails (diagnosis, not part of the decision)
- **The weights have no position term.** `exp(log_fr_pen)` is shrunk towards a prior that gives every outfield player a
  share of about 0.02-0.03. Defenders together hold about 4% of the summed weight (2022-23: 29.6 of 864) but took 1
  penalty in five seasons. With gamma = 1, a team's penalties are spread thinly over everyone who starts. The
  `pen_att` GLM has position terms that correct this. The allocation drops them.
- **Higher gamma concentrates on the wrong player.** In every fold it is clearly worse (gamma 2-4). The shrunk
  share does not rank deputies well: a deputy's on-pitch share is near 0 by construction, which is the problem this
  plan set out to fix.
- **c_pen is above 1 (1.06-1.26).** R_T x f under-counts the starters' penalties.

## Possible follow-up (a new pre-registered plan, not a rescue)
Allocate with the `pen_att` GLM's own per-minute rate, r_j = h_j / f_j, in place of `s_j ^ gamma`. That rate already
carries position, team strength and the shrunk share, with no free parameter:

    a_i = c * R_T * f_i * r_i / (r_i + sum_{j != i} p_j r_j)

Deputy identification may still need a feature the model lacks, such as penalties taken in earlier matches when the
regular taker was absent.

# Version 2 (`docs/PENALTY_TAKER_PLAN_V2.md`, committed 088969c before the run)
Run 2026-12-17: `analysis/42_penalty_takers.py --v2`; output `data/analysis/penalty_takers/stage1_v2.json`.

## Stage 1 verdict: STOP (stage 2 not run)

| Rule | Result | Pass |
|---|---|---|
| Primary: log-likelihood, v2 minus current, 95% CI excludes 0 | +12.75 (-0.37 to +25.51) | no (just) |
| Better in at least 4 of 5 folds | 4 of 5 (2024-25: -1.22) | yes |
| No position or lambda quintile further from 1 by more than 0.03 | worst +0.10 (quintile 3: 0.824 -> 0.719); MID 1.018 -> 0.943 | no |

c (walk-forward): 1.07, 1.28, 1.23, 1.18, 1.15 for 2020-21..2024-25.

| Subgroup: starters' summed attempts | current | v2 |
|---|---|---|
| main taker started (any h) | 0.88 | 0.86 |
| main taker absent (any h) | 1.48 | 1.11 |
| main taker h >= 0.10, started | 0.84 | 0.93 |
| main taker h >= 0.10, absent | 1.80 | 1.49 |

## Report-only: who takes an absent taker's penalties
These are the 162 scored team-matches where the main taker did not start and the starters took a penalty. The table
gives the share of those attempts taken by the starter ranked first by each method.

| Ranked by | Share |
|---|---|
| v2 a_i | 0.51 |
| current h | 0.50 |
| deputy history (ties broken by h) | 0.39 |

Deputy history does not identify deputies better. It is not a candidate feature on this evidence.

## Diagnosis (not part of the decision)
- **The allocation itself helps.** The absent-taker subgroups move most of the way towards 1, and the primary is
  positive in 4 of 5 folds.
- **The level factor hurts.** c is set from earlier seasons, and 2020-21 had unusually many penalties (0.0139 per
  starter, against about 0.011 otherwise). So c was 1.18-1.28 in the folds after it. Every scored position and
  quintile ends up over-predicted (MID 0.94, quintile 3 0.72). The goal-conservation plan failed the same way: a
  walk-forward level factor lagging a shift in level.
- **Both reallocation attempts fail on level calibration, not on allocation.** Any further version would be the third
  design tuned on the same development seasons. Its stage 1 would carry little evidential weight. The sealed season
  would have to decide.
