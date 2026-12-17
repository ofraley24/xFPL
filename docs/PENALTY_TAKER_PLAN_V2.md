# Penalty-taker reassignment, version 2: pre-registered plan

**DRAFT, 2026-12-17. Not yet run.** This is a new plan, not a rescue of version 1 (`docs/PENALTY_TAKER_PLAN.md`,
stopped at stage 1, `docs/PENALTY_TAKER_RESULTS.md`). The version 1 results are known while writing it: the same
development seasons are reused, so the version 1 diagnosis has informed this design. That is stated here and in the
results. The sealed 2025-26 check stays the clean test.

## What changes from version 1
Version 1 allocated a team penalty rate by `exp(log_fr_pen) ^ gamma`. Those weights have no position term (defenders
held about 4% of the weight and took 1 penalty in five seasons), and gamma had to be chosen. Version 2 allocates by
the `pen_att` GLM's own per-minute rate. That rate already carries position, team and opponent strength and the
shrunk share. The allocation has no free shape parameter.

## Method
For team-match T, focal player i (counted as starting), and team-mates j with balanced P(start) p_j:

    r_j = h_j / f_j                                    (the GLM's expected attempts per full match on the pitch)
    a_i = c * R_T * f_i * r_i / (r_i + sum_{j != i} p_j r_j)

- h_j: the current prediction, the `pen_att` GLM's point estimate over the start-conditional minutes distribution.
  GKP 0.
- f_j: E[minutes | start] / 90.
- R_T: the version 1 team model. Poisson GLM of a team's penalty attempts per match (by anyone) on log lamf,
  log lama and home, fitted per fold on the training seasons 2016-17..s-1.
- c: a walk-forward level factor. It is actual / predicted starters' attempts over earlier development seasons;
  2019-20 is a burn-in, its own ratio, not scored.
- p_j: the walk-forward balanced P(start) (`41`'s `balance`, `availability_predictions.parquet`). Live: the
  forecast's balanced, flag-adjusted P(start).
- With r in place of s^gamma there is nothing to choose. The only fitted quantities are R_T's coefficients and c,
  both walk-forward.

## Stage 1: penalty attempts only (saved fold models)
Rows: outfield starters, 2020-21..2024-25. Code: `analysis/42_penalty_takers.py --v2` (version 1 output unchanged).
- **Primary:** paired Poisson log-likelihood of `tgt_pen_att`, version 2 minus current (current = h), summed over
  rows. 95% CI by block bootstrap over (season, gameweek).
- **Secondary:**
  - actual / predicted by position and lambda quintile;
  - main-taker-absent and main-taker-started subgroups (top h in the team-match);
  - c per fold;
  - version 1 for reference.

Go to stage 2 only if all of these hold:
- the primary CI excludes 0 in favour;
- version 2 is better in at least 4 of 5 folds;
- no position or lambda quintile ratio is further from 1 by more than 0.03.

## Report-only arm (does not affect the decision)
**Deputy history.** For each player, his penalty attempts in earlier matches of the last 540 days in which the team's
then-main taker did not start. Then report how often the absent-taker penalties went to the starter ranked first by:
- version 2's a_i;
- this count;
- the current h.

If the count identifies deputies clearly better, it becomes a candidate feature for a later plan. It is not added to
any model here.

## Stage 2, sealed check, adoption
As in version 1, with the switch `PEN_REALLOCATION` (default False; False reproduces current output exactly):
- **Stage 2 primary:** mean per-gameweek RMSE of the full expectation over players owned 1% or more. Adopt if:
  - it is not worse and is better in at least 4 of 5 folds;
  - xP given a start RMSE is not worse by more than 0.002;
  - gate G6 holds.
- **Sealed:** score 2025-26 once. The point estimate must not be worse.
- **Adoption:** a dated entry in `docs/PROTOCOL_AMENDMENTS.md`. No archived forecast is regenerated.

## Out of scope
- Deputy-specific conversion.
- Taker news.
- Reallocating the penalties of a taker substituted off.

## Outputs
- `data/analysis/penalty_takers/stage1_v2.json`;
- `docs/PENALTY_TAKER_RESULTS.md`, with a version 2 section added.
