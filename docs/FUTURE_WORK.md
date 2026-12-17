# Future work

Open items, grouped by area. Each says what is wrong or missing and the evidence for it, so it can be
prioritised later. Results referred to are in docs/HIGH_END_PLAN.md, docs/HORIZON_RESULTS.md and the
evaluation reports.

## Not yet completed (availability work, started 2026-10-17)
- **Track record of the full model: built 2026-10-19.** 29_track_record.py scores every registered player
  (played or not) with the full model against FPL's ep_next, next to the starters-only comparison; the site's
  Track record page shows both. First real scores after gameweek 7 (the first schema-3 forecast).
- **Findings of the full-mixture backtest (docs/FULL_XP_RESULTS.md, all six development seasons, 2026-10-18).**
  Overall actual/predicted 0.988 (sanity rule passes; every season 0.967-1.000), mixture PIT 0.501 / 0.799,
  within-GW rank correlation over all players 0.58 vs 0.50 for form. Three errors remain, by season:
  - Substitute minutes predicted too long in every season (by 1.9-4.0 minutes; 21.5 vs 18.9 overall). Still so in
    2026-27 GW7-15: 20.8 vs 18.6, and points per substitute appearance 1.34 predicted vs 1.16 actual.
  - The lowest fifth of P(start) is over-predicted only from 2022-23 (actual/predicted 0.75-0.80;
    0.98-1.07 before), i.e. since five substitutes: the five-substitute era has fewer seasons to learn from.
  - Defenders (0.92-0.93) and goalkeepers (0.87-0.96) over-predicted from 2022-23, in line with the
    clean-sheet drift; earlier seasons are within 3% except goalkeepers in 2021-22 (0.95).
  - Points given a substitute appearance are well calibrated overall (0.997); goalkeepers (26 appearances,
    0.73) are too few to judge.
- **Long-horizon availability.** After recalibration, mean P(start) runs 2-3% high at h = 6-8 (0.324 vs 0.314
  at h = 8).

## Availability and substitutes
- **A dedicated model for substitute appearances.** xP given a substitute appearance currently reuses the
  start simulation with a substitute-minutes distribution. Substitutes enter in particular game states
  (chasing a game, protecting a lead), and the per-minute rates were estimated mostly on starters' minutes.
  A remodel would condition on game state and minute of entry, and simulate the substitute as joining a match
  already in progress.
- **Substitutes in the bonus ranking.** Substitutes are a probabilistic slot in the starters' bonus ranking;
  a substitute's own bonus comes from simulating him in place of a starter with short minutes.
- **Substitute minutes by player.** The substitute-minutes distribution is by position (and rule era) only;
  some players are habitually introduced early or late.
- **Availability correlated across gameweeks.** An injury or suspension usually spans several gameweeks, so
  the spread of a multi-gameweek total is wider than independent weeks imply. Expected values are unaffected;
  intervals over a horizon need a joint model of availability (e.g. a Markov chain over available / doubtful
  / out).
- **Double gameweeks share availability.** Both fixtures of a double gameweek depend on the same fitness and
  selection; the same correlation as above, within one gameweek.
- **Calibrate FPL's availability flags: tested 2026-12-17, not live.** A learned second stage on flags and
  transfers 24 h and 48 h before the deadline (variant C) passes its pre-registered rule against the heuristic
  `apply_flags` in every season and target (docs/AVAILABILITY_FLAGS_RESULTS.md; history rebuilt by
  pipeline/13_build_hist_flags.py). Still open: a dated amendment and the late (T-48 h / T-24 h) forecast runs.
- **Why a player missed matches (injured vs dropped).** The availability model sees only minutes and start
  history, so a 0 is the same whether the player was injured, an unused substitute or left out of the squad;
  FPL flags affect only the next gameweek (26_forecast.py), never the history. A player back from injury and
  one who has lost his place look alike, and a strong season-long record keeps P(start) high for the latter.
  Example (GW15, 2026-12-12): Semenyo P(start) 0.69 with 1 start in GW11-14 and FPL status available; 8
  players had P(start) > 0.6 with at most one start in the last four. Candidate feature, from the FPL
  snapshots' status history: whether the player was flagged (i/d/s/n) during each run of missed fixtures
  (e.g. share of the absent streak flagged). Partly addressed: the flags second stage (above) uses the flag at the
  deadline, not the flag history of earlier absences. Historical flags now exist from 2020-21
  (pipeline/13_build_hist_flags.py). Still needs the history feature, a refit, the walk-forward check and a dated
  amendment.
- **Daily refresh for flag changes: built 2026-12-13** (analysis/37_flags_refresh.py; docs/PROTOCOL_AMENDMENTS.md).
  Still open: whether the track record should score the last flags refresh before the deadline instead of the forecast.
- **Team news and press conferences.** Not used; the site's toggle back to "xP if he starts" covers news the
  model cannot see.

## Points given a start
- **Forwards' bonus.** Under-predicted by 5 to 10% in seasons with unchanged BPS rules, by both bonus models
  tried; a joint match simulation and a BPS regression did not remove it.
- **BPS rule changes (2024-25, 2025-26, 2026-27).** Learned only as training data accumulate. Applying the
  published rule weights fixes the ranking of real events but exposes an opposite error in the simulated
  defenders' events, which has to be found first (audit the simulated defensive events season by season).
- **Clean-sheet drift.** Over-predicted in 2023-24 (obs/pred 0.79) and 2024-25 (0.89); not predictable from
  earlier data with the league goal rate or the recent residual.
- **Premium attackers in decline.** The 2025-26 top-10 gap is mostly goals of a few premium players whose
  output fell (one player is 27% of it). Candidate signals: age, recent minutes load.
- **Players who changed club.** Over-predicted by about 7% in gameweeks 1-10 (0.93 actual/xP; goals 0.84),
  converging by mid-season. Down-weight history from the previous club in the talent shares.
- **Promoted teams' starting rating.** New teams start at the league average and returning teams resume a
  stale rating; promoted sides scored 0.89 of predicted goals in gameweeks 1-5 (weak evidence, 120
  team-matches). A walk-forward prior from past promoted teams.
- **Mid-season refit.** Refit the coefficients after gameweeks 5 and 19 with the new season's data. Expected
  to be small; cheap to test.
- **Joint team simulation.** Team-mates' goals and assists are not tied to a team score. Single-player xP is
  unaffected, but covariances between players (stacks, captaincy against an opposing keeper) are not usable.
  Partly built: coupled match events in simulate_fold (`COUPLED_EVENTS`, switched off;
  docs/PROTOCOL_AMENDMENT_DRAFT_coupled_events.md, not adopted).
- **Model discrepancy in the uncertainty.** Epistemic variance covers parameter uncertainty within the model,
  not error in its form; size a discrepancy term from out-of-sample calibration error.
- **Minutes given a start.** Only modestly better than simple baselines.

- **Penalty-taker reassignment: paused 2026-12-17.** When the usual taker does not start, team-mates take 1.5-1.8x
  the penalties the model gives them. Two pre-registered reallocations stopped at stage 1 (docs/PENALTY_TAKER_RESULTS.md):
  the allocation fixes most of the absent-taker gap, but the walk-forward level factor mis-calibrates every group. If
  resumed: a version 3 without a level factor, judged mainly on the sealed 2025-26 season (the development seasons
  have informed three designs). Goal conservation (open play) stopped the same way (docs/CONSERVATION_RESULTS.md).

## Evaluation and benchmarks
- **A clean FPL benchmark: built.** 29_track_record.py scores each forecast against FPL's ep_next from the
  pre-deadline snapshots, and 2025-26 was scored the same way. External benchmarks: Onside (from GW16, sent
  weekly) and FPL Bench (not entered). On FPL Bench's scoring, GW1-15 of 2026-27 places the model about 14th of
  18 with flags (docs/ODDS_TEAM_XG.md, correction).
- **A clean test set.** 2026-27 gameweeks 1-6 have been scored several times; score the remaining gameweeks
  once, at the end of a fixed period.
- **Intervals over horizons.** Per-fixture quantiles are validated; sums over gameweeks are not
  (docs/HORIZON_RESULTS.md).
