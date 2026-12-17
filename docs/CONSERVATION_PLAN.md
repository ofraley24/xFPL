# Soft conservation of player goals against the team total: pre-registered plan

**DRAFT, 2026-12-17. Not yet run.** Written before any run of the method below. Everything in "Evidence so far" was
measured before this plan was written; nothing after it has been.

## Question
Each player's open-play goal rate comes from his own history (team lambda x shot share x shot quality, then the
walk-forward spline calibration). Nothing makes a team's players add up to the team's expected goals for the
match. When a high-share attacker is out, his share is not passed on to whoever plays instead. Does partially
scaling each team's player goal rates towards the team total, using who is expected to start, predict goals better?

## Evidence so far (development seasons 2019-20..2024-25, `full_xp` predictions; measured 2026-12-17)
- Team level is already consistent. Starters' predicted goals divided by their actual goals is 0.96-1.07 in every
  quintile of team lambda.
- "Top attacker" means the team's player with the highest predicted goals given a start, using deadline information only.

| Top attacker's xG given a start | Top attacker | Team-matches | Other MID/FWD starters: actual / predicted goals (95% CI) | Team goals / lambda |
|---|---|---|---|---|
| >= 0.45 | started | 921 | 0.96 (0.89-1.02) | 0.99 |
| >= 0.45 | absent | 358 | 1.12 (1.02-1.21) | 0.99 |
| >= 0.30 | started | 2,106 | 0.99 (0.94-1.04) | 0.99 |
| >= 0.30 | absent | 1,114 | 1.05 (0.99-1.11) | 0.93 |

- When a star (>= 0.45) is absent, the team still scores its lambda, but the others score 0.17 goals per match more
  than predicted. That is 28% of the star's expected goals. With the star playing, starters are slightly over-predicted
  (0.95). Three thresholds were looked at; only the top one clears its CI. This is suggestive, not conclusive.
- A lesser top attacker's absence lowers the team's goals (0.93 of lambda). That is a team-rating question, outside
  this plan.
- Ceiling: player-level gains from better team totals have been small (odds experiment, `docs/ODDS_TEAM_XG.md`).
  The expected RMSE gain is small, concentrated on the deputies of absent stars.

## Method
For a team-match T with team expected goals lambda_T (`xg_for_pi`) and a focal player i:

    S_T,i = g_i + sum over team-mates j != i of p_j * g_j
    k_T,i = clip( (c * lambda_T / S_T,i) ^ eps , 0.5, 2 )
    open-play goal rate of i  ->  k_T,i * (calibrated open-play goal rate of i)

- g_j: the calibrated open-play expected goals of j given a start (expected minutes included). Penalties are
  excluded: the taker fraction is a separate component.
- p_j: P(start), balanced to 11 per team-match and the five-sub era's P(sub) target (2026-12-13 amendment).
  Backtest: walk-forward availability predictions (`availability_predictions.parquet`; no FPL flags exist before
  October 2026). Live: the forecast's balanced, flag-adjusted P(start).
- The focal player counts as starting (p_i = 1) in his start copy. In his substitute copy, S is computed without him
  and the same k is applied to his substitute rate.
- c: the ratio of the summed g of actual starters to lambda over the earlier seasons' out-of-sample team-matches,
  fitted walk-forward. k averages about 1 by construction, so the change redistributes and does not move the level.
  (The spline calibration keeps the level.)
- eps (elasticity) ranges over 0 (current model), 0.1, ..., 1. For test season s it is chosen walk-forward by the
  primary metric on seasons 2019-20..s-1. 2019-20 is a burn-in and is not scored. The sealed 2025-26 season uses eps
  from all development seasons. eps = 0 must reproduce the current predictions exactly.
- Assists: the same k applied to the assist rate is reported only, not adopted under this plan.

## Stage 1: goals only, on saved predictions (cheap; no simulator change)
Rows: starters in development seasons 2020-21..2024-25, using the existing dev-fold predictions.
- **Primary:** paired difference in Poisson log-likelihood of open-play goals (`tgt_np_goals`), conserved minus
  current, summed over rows. 95% CI by block bootstrap over (season, gameweek).
- **Secondary:**
  - actual / predicted goals by position, by team-lambda quintile and by P(start) decile;
  - the star-absent subgroup above (should move towards 1);
  - per-fold eps and c.

Go to stage 2 only if all of these hold:
- the primary CI excludes 0 in favour of conservation;
- conservation is better in at least 4 of the 5 folds;
- no position or lambda quintile's actual / predicted ratio moves further from 1 by more than 0.01.

## Stage 2: full points (simulator)
- Apply k inside `13_xp_model.simulate_fold` to the open-play goal rate before the draws, behind a switch
  (`GOAL_CONSERVATION`, default False). False must reproduce current output exactly. Bonus, assists (when coupled)
  and the points distribution then follow from the simulated goals.
- Rerun the development folds for xP given a start (`13`) and the full expectation (`31`) with eps and c from stage 1.

**Primary:** RMSE of the full expectation, scored FPL Bench's way. Rows are every registered player-fixture owned
1% or more (owner share = selected / (sum of selected / 15)). The statistic is the mean per-gameweek RMSE.

**Secondary:**
- xP given a start RMSE on starters;
- within-gameweek rank correlation;
- log score of the points distribution;
- the star-absent subgroup's points.

**Adopt** if all of these hold:
- the primary is not worse (point estimate of the difference <= 0) and better in at least 4 of 5 folds;
- xP given a start RMSE is not worse by more than 0.002;
- gate G6 still holds on the dev output.

## Sealed check and adoption
- If stage 2 passes, score the sealed 2025-26 season once with the stage 2 primary. The point estimate must not be
  worse.
- The 2026-27 gameweeks played so far are reported, not used for the decision. They have been scored many times.
- Adoption is a dated entry in `docs/PROTOCOL_AMENDMENTS.md`. No archived forecast is regenerated.
- The training fingerprint (G4) is unaffected: there is no refit. eps and c go into the model file's metadata.

## Out of scope (possible follow-ups)
- Team lambda responding to absences (the 0.93 result).
- Penalty-taker reassignment when the taker is out.
- Coupling with `COUPLED_EVENTS` (that draft is independent; if both are adopted, conservation is applied first).

## Outputs
- `analysis/41_goal_conservation.py` (stage 1, and the stage 2 driver);
- `docs/CONSERVATION_RESULTS.md`;
- `data/analysis/conservation/`.
