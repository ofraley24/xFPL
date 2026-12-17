# Penalty-taker reassignment: pre-registered plan

**DRAFT, 2026-12-17. Not yet run.** Written before any run of the method below. "Evidence so far" was measured before
this plan was written.

## Question
A player's expected penalty attempts come from the `pen_att` GLM: positions, team and opponent lambda, and
`log_fr_pen`. `log_fr_pen` is his shrunk share of the team's penalties *while he was on the pitch*
(L540_pen_att / L540_team_pen_on). A deputy who was on the pitch when the regular taker took the penalties has a share
near 0. When the regular taker does not start, nobody inherits his penalties, and the team's penalties disappear from
the forecast. Does allocating a team penalty rate among the expected starters predict penalty attempts better?

## Evidence so far (development seasons 2019-20..2024-25, measured 2026-12-17)
- h = expected penalty attempts given a start (the pen_att GLM's point estimate over the start-conditional minutes
  distribution, saved dev-fold models).
- "Main taker" = the team's player with the highest h in that team-match.
- The table shows penalty attempts by the team's actual starters, summed per team-match.

| Main taker's h | Main taker | Team-matches | actual / predicted (95% CI) | actual per match | predicted per match |
|---|---|---|---|---|---|
| any | started | 2,773 | 0.87 (0.78-0.96) | 0.129 | 0.149 |
| any | absent | 1,782 | **1.46 (1.27-1.66)** | 0.114 | 0.078 |
| >= 0.10 | started | 1,036 | 0.84 (0.72-0.97) | 0.172 | 0.205 |
| >= 0.10 | absent | 451 | **1.71 (1.36-2.08)** | 0.173 | 0.101 |

- When a main taker is absent, his team-mates take as many penalties as when he plays (0.173 against 0.172 per match),
  but the model gives them 0.101.
- When the main taker starts, the starters are over-predicted (0.84-0.87): deputies keep part of their share although
  the taker is on the pitch.
- Both are the same flaw. On-pitch shares are not allocated as one penalty taker at a time.
- Size: about 0.07 attempts per absent-taker match, roughly 0.25-0.35 FPL points that belong to the deputy.

## Method
For team-match T, focal player i (counted as starting), and team-mates j with balanced P(start) p_j:

    w_j   = s_j ^ gamma,   s_j = exp(log_fr_pen_j)            (shrunk historical penalty share; GKP: 0)
    a_i   = R_T * f_i * w_i / (w_i + sum_{j != i} p_j w_j)
    R_T   = exp(b0 + b1 log lamf_T + b2 log lama_T + b3 home)  (team penalty attempts per match)

- R_T: Poisson GLM fitted on the training seasons of each fold. One row per team-match; the outcome is the team's
  penalty attempts by anyone.
- f_i: player i's expected share of the match on the pitch, E[minutes | start] / 90 from the start-conditional
  minutes model. A taker substituted off cannot take later penalties. The share his early exit leaves is not
  reallocated: stated limitation.
- c_pen: a walk-forward level factor, actual / predicted starters' attempts on earlier seasons (2019-20 burn-in:
  its own ratio, used only to choose gamma), applied to a_i.
- gamma: from {1, 2, 3, 4}. Higher gamma concentrates penalties on the most established taker. Chosen walk-forward by
  the primary metric on 2019-20..s-1. The sealed 2025-26 season uses gamma from all development seasons.
- p_j: walk-forward availability predictions, balanced to 11 and the substitute target, as in
  `analysis/41_goal_conservation.py`. Live: the forecast's balanced, flag-adjusted P(start).
- Conversion stays team-wide (the Beta posterior), unchanged. Deputies converting worse is out of scope.

## Stage 1: penalty attempts only (saved fold models, no simulator change)
Rows: outfield starters, development seasons 2020-21..2024-25.
- **Primary:** paired difference in Poisson log-likelihood of `tgt_pen_att`, reallocated minus current (current =
  h), summed over rows. 95% CI by block bootstrap over (season, gameweek).
- **Secondary:**
  - actual / predicted attempts by position and team-lambda quintile;
  - the main-taker-absent and main-taker-started subgroups above (both should move towards 1);
  - per-fold gamma and c_pen.

Go to stage 2 only if all of these hold:
- the primary CI excludes 0 in favour of reallocation;
- reallocation is better in at least 4 of the 5 folds;
- no position or lambda quintile's actual / predicted ratio moves further from 1 by more than 0.03 (looser than the
  goals plan's 0.01: penalties are about one tenth as frequent).

## Stage 2: full points (simulator)
- `13_xp_model.simulate_fold` uses a_i for the penalty-attempt rate, behind a switch (`PEN_REALLOCATION`, default
  False). False must reproduce current output exactly.
- Rerun the development folds for xP given a start (`13`) and the full expectation (`31`).

**Primary:** mean per-gameweek RMSE of the full expectation over players owned 1% or more, every registered
player-fixture (as in `docs/CONSERVATION_PLAN.md`).

**Secondary:**
- xP given a start RMSE on starters;
- rank correlation;
- points of deputies in taker-absent matches.

**Adopt** if all of these hold:
- the primary is not worse (point estimate <= 0) and better in at least 4 of 5 folds;
- xP given a start RMSE is not worse by more than 0.002;
- gate G6 still holds.

## Sealed check and adoption
- If stage 2 passes, score the sealed 2025-26 season once with the stage 2 primary. The point estimate must not be
  worse.
- 2026-27 is reported, not used for the decision.
- Adoption is a dated entry in `docs/PROTOCOL_AMENDMENTS.md`. No archived forecast is regenerated.
- G4 is unaffected: there is no refit of existing components. R_T's coefficients, gamma and c_pen go into the model
  file.

## Out of scope
- Deputy-specific conversion rates.
- Taker changes announced in the news.
- Reallocating the penalties of a taker substituted off.
- Interaction with goal conservation (stopped at stage 1, `docs/CONSERVATION_RESULTS.md`).

## Outputs
- `analysis/42_penalty_takers.py`;
- `docs/PENALTY_TAKER_RESULTS.md`;
- `data/analysis/penalty_takers/`.
