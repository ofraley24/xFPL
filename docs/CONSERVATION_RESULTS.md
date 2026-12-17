# Soft conservation of player goals: results

Plan: `docs/CONSERVATION_PLAN.md` (committed b7cadd3 before any run). Script: `analysis/43_goal_conservation.py` (numbered 41 when run and in the plan; renamed 2026-12-17 because
`analysis/41_availability_flags.py` has the same number).
Outputs: `data/analysis/conservation/` (`g_<season>.parquet`, `stage1.json`). Run 2026-12-17.

## Clarifications fixed before the first scored run
- g (the calibrated open-play expected goals given a start) is recomputed from the saved development-fold models.
  The saved predictions hold goals including penalties only. Both arms of the comparison use this same g.
- 2019-20 is the burn-in fold. It has no earlier out-of-sample season for c, so its own ratio is used there, only to
  choose eps for later folds. Its model has no calibration (no earlier pool), so its g is the uncalibrated estimate,
  as in 13.
- Substitute target for balancing: earlier seasons of the same five-substitute era, else all earlier seasons.

## Stage 1 verdict: STOP (stage 2 not run)
Rows: 37,536 outfield starters, 2020-21..2024-25.

| Rule | Result | Pass |
|---|---|---|
| Primary: open-play goal log-likelihood, conserved minus current, 95% CI excludes 0 | +8.14 (0.54 to 15.68) | yes |
| Better in at least 4 of 5 folds | 4 of 5 (2024-25: -3.37) | yes |
| No position or lambda quintile actual/predicted further from 1 by more than 0.01 | worst: weakest-team quintile 1.040 -> 1.056 (+0.016) | **no** |

- Walk-forward eps: 0.2, 0.2, 0.3, 0.4, 0.5. c: 0.89, 0.87, 0.83, 0.82, 0.79.
- The gain is +0.0002 log-likelihood per row. That is very small.

### Calibration (actual / predicted open-play goals, starters)

| | current | conserved |
|---|---|---|
| DEF | 1.057 | 1.033 |
| MID | 1.034 | 1.024 |
| FWD | 1.024 | 1.025 |
| lambda quintile 1 (weakest) | 1.040 | 1.056 |
| lambda quintile 2 | 1.046 | 1.051 |
| lambda quintile 3 | 0.963 | 0.960 |
| lambda quintile 4 | 1.047 | 1.037 |
| lambda quintile 5 (strongest) | 1.061 | 1.032 |

### Star-absent subgroup (other MID/FWD starters; top = highest g in the team-match)

| | team-matches | current | conserved |
|---|---|---|---|
| top g >= 0.45, started | 447 | 0.952 | 0.957 |
| top g >= 0.45, absent | 158 | 1.016 | 1.006 |
| top g >= 0.30, started | 1,344 | 1.030 | 1.027 |
| top g >= 0.30, absent | 651 | 1.075 | 1.063 |

## Observations (not part of the decision)
- **The open-play effect is smaller than the motivating test.** That test ranked "top attacker" by total expected
  goals, penalties included, and found others at 1.12 when the star was absent. Ranked by open-play g, the subgroup
  is 1.016 and conservation barely moves it. Part of the earlier signal is probably penalties: the absent star is often
  the taker. Separating open play from penalties on the saved predictions is not clean, because penalties are only
  available as total minus g.
- **c lags a trend.** Starters' share of the team total fell over these seasons (0.89 to 0.79; more substitutes and
  more substitute goals). The walk-forward c is therefore too high each season, and k averages 1.016, not 1.
  Conservation added level as well as redistributing, which is likely part of why the weakest-team quintile moved
  away from 1.
- 2024-25, the most recent fold, prefers eps = 0 (every eps > 0 loses).

## Possible follow-ups (each a new pre-registered plan, not a rescue of this one)
- Penalty-taker reassignment when the usual taker does not start.
- Conservation with k normalised to mean 1 within each gameweek (pure redistribution, no level change).
