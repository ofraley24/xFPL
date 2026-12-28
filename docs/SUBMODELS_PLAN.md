# Match-event sub-models (corners, defensive volume, others): plan

Written 2026-12-28, before any run. Owner's idea: predict a team's corners for the match-up and feed that to the goal and assist models; the same for
defensive actions and defcon. Research only: nothing here changes a live file.

## Already known
- Static set-piece inputs add nothing (`STARTER_RANKING_RESULTS.md` S1/S2; `OUTSIDE_DATA_RESULTS.md`, script 76). **New here:** a match-specific corner
  forecast, and its interaction with how much of a player's threat comes from corners.
- A season-to-date opponent effect on defcon helped in 2025-26 but not in earlier seasons (`MODEL_V2.md`). **New here:** a team x opponent volume model.

## Set-up
- Baseline: v2's component models with the match's own odds as team rates, as v4 uses. Starters, actual minutes given, each season predicted from earlier seasons.
- Development 2019-20..2024-25. 2025-26 is scored once at the end, only for what passes. It has been looked at many times and is a weak confirmation. 2026-27 is not used.
- Inputs as of the gameweek deadline.

## Order
1. **Sub-models.** Corners per team: league mean, rolling averages, Poisson on strength + rolling averages (the owner's proposal), team attack x opponent defence model, with odds.
   The same for corner xG and for defensive actions.
2. **Ceiling.** Give the player models the match's ACTUAL corners / corner xG / defensive volume. If that gains little, no forecast of it can help.
3. **Candidates**, forecast volume in the player models:
   - G1 goals = corner goals + other goals, two rates, the first scaled by forecast corner xG. A1 the same for assists.
   - G2/A2 one extra input: log(1 - c + c x R), c = share of the player's threat from corners, R = forecast corner volume relative to average, over the same for total goals.
   - D1 defcon with log forecast defensive volume of the team against this opponent.
4. **Other sub-models**: shots on target faced (saves), referee and fouls (yellow cards), penalties by team and referee, and what step 2 suggests.

## Pass rule
A candidate passes if its out-of-sample log-likelihood gain over the baseline, pooled over development, exceeds 2 per added parameter, has a 95% match-bootstrap
interval above zero, and is positive in at least 5 of 6 seasons (4 of 5 for defcon, whose data start later); then 2025-26 must not be negative. For passes, the change in points MSE is reported.
Variants beyond those named are exploratory and are reported as such, with the number tried.

## Note after development, before 2025-26 (2026-12-28)
D1 as worded (log forecast volume alone) misses the rule: +15.9 nats (-3.2 to +35.2). The version relative to the volume behind the player's own rate, written into script 135
before its first run but not named above, gives +123 to +157 in 5/5 seasons. Frozen for 2025-26: "volume + seen by pos" (four inputs). The other rows are printed for information.
No corner candidate passed, so none goes to 2025-26.
