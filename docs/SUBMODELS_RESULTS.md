# Match-event sub-models: results

Run 2026-12-28. Plan: `SUBMODELS_PLAN.md`. Scripts: `analysis/research/132`-`139`. Research only, nothing live changed. 2026-27 not used.
Gains are out-of-sample log-likelihood (nats) over v2's component models with the match's own odds (as v4), starters, 95% match bootstrap.

| Idea | Development | 2025-26 | Verdict |
|---|---|---|---|
| Corners -> goals | -1.0 (-2.8, +0.8) | not run | no |
| Corners -> assists | -3.6 (-9.1, +2.1) | not run | no |
| **Defensive volume, team x opponent -> defcon** | **+157 (+120, +193), 5/5 seasons** | **+23.6 (+7.8, +38.9), 7/8 blocks** | works; small in points |
| Yellow cards, team x opponent | +32 (+17, +46), 5/6 | +0.3 (-5.6, +6.0) | passes on paper, negligible |
| Shots on target faced -> saves | +1.4 (-6.6, +9.1) | not run | no |
| Penalties by team and referee | -1.4 (-6.4, +3.5) | not run | no |
| Opponent weakness by position; headers (exploratory) | within 0.7 of zero | not run | no |
| Player's defcon rate in the bonus ranking (exploratory) | +146, 5/5; points MSE +0.002 | +20; points MSE -0.011 (-0.017, -0.005) | mixed: a lead |

## Corners
- Corners can be forecast: correlation 0.42 for Poisson on strength + rolling averages, 0.43 for team attack x opponent defence with odds. Odds alone give 0.42.
- **Ceiling: the match's ACTUAL corner count adds nothing to goals (-0.4, -1.4 to +0.6)** and +8 to assists. No forecast of the count can do better in this form.
- Actual corner xG would add 98 (goals) and 27 (assists), but it is mostly chance: the best forecast explains 4% of its variance.
- Same answer for the 10% of players most dependent on corners, for a separate corner-goals model (worse, -13), and without own odds (as in gameweeks 2-8).
- Set-piece talent is already in the players' lagged shot and xA shares; about 3% of corners lead to a goal.

## Defensive volume
- Team level, R2 over the mean, odds alone -> best model: clearances, blocks and interceptions 0.17 -> 0.29; tackles 0.02 -> 0.16; recoveries 0.03 -> 0.37.
- What works is the forecast **relative to the volume behind the player's own 200-day rate** (coefficients about 0.8 and -1.1, by position group). The forecast alone, as the plan
  worded it, misses the rule (+15.9, -3.2 to +35.2). The relative form was in the script before its first run but not in the plan. Nine versions were tried.
- Placebo, another match of the same team: +52 in development, +12 in 2025-26. This match's forecast beats it by +106 (+74, +137) and +11 (-0.6, +23): the match-up is real,
  part of the gain is correcting each player's rate for his team and for level drift between data sources.
- Where the new model moved a chance by 5 points or more: up 0.33 -> 0.41, actual 0.45; down 0.32 -> 0.24, actual 0.27 (development). 2025-26: 0.30 -> 0.37, actual 0.41; 0.31 -> 0.22, actual 0.24.
- 2025-26: all of the gain is in defenders (+24); midfielders and forwards none (-0.6). In development both gained.
- The gain is the same without own odds, so it would apply to all eight forecast gameweeks.
- **Points MSE, starters:** 2020-21..2024-25 re-scored as if defcon points had existed -0.012 (-0.017, -0.006), 5/5 seasons. 2025-26 +0.001 (-0.009, +0.011): the defcon part improved
  (-0.005; -0.008, -0.003), but defenders' other points happened to go the other way. An effect of about 0.005 is too small for one season to show. For scale, v4 gained about 0.13 over v3.
- Defenders' hits stay about 10% above predicted in 2025-26 with or without this.

## Other notes
- Bonus: defensive actions carry more BPS under the 2025-26 rules, which may be why the gain appears only then. 2025-26 cannot both suggest and confirm it: test on 2026-27.
- Leak test: corrupting every match from 2023-24 GW20 on changes none of the team forecasts for deadlines up to then. The player side uses strictly earlier matches by construction; not corrupted separately.
- 2025-26 has been looked at many times and is a weak confirmation.

## If adopted
Adopted 2026-12-28 by the owner, with yellow cards: v4dc, live from gameweek 18 (`MODEL_V4DC.md`).
Inputs are already collected (FPL publishes the counts since 2025-26). Needs: the team volume model at each refresh, a refit of `fit_dc` with four more inputs, the owner's decision
and a dated amendment.
