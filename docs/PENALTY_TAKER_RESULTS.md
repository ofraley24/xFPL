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
