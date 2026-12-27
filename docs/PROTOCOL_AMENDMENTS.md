# Protocol amendments

Dated amendments to the research protocol (`PROTOCOL.md`, which is kept local and not in git). Changes are made here as dated entries, never as silent edits.

**2026-12-05: forecast gate G4 (training data unchanged) compares to float rounding, not bit-exactly.**
The pipeline moved from macOS to Windows (Python 3.10, same pinned packages). The time-decayed player features
(`L180_*`, `L365_f_*`, `L540_*`, 39 columns) come out different in the last bits on the new machine, relative
difference at most 1.5e-15 (machine precision), with every other value identical, so the bit-exact `train_hash`
no longer matched although the training data are the same. G4 now also accepts a tolerance fingerprint
(`13_xp_model.frame_fingerprint`): column names and order, row count, every non-float column exactly, and per
season and float column the count, NaN count, sum, sum of absolute values and a position-weighted sum, equal to
a relative 1e-11. The bit-exact hashes are still checked first and still saved with each model. The fingerprint was
added to the live 2026-27 model from the Mac's master table of 2026-11-26 (`analysis/33_backfill_fingerprint.py`;
original model file kept as `.bak_20261205`); models fitted from now on save it themselves. Detection limits,
measured: a change to a single value is caught from about 1e-6 relative, not at 1e-9; changes to rows, order,
columns and any non-float column are caught exactly. No model, coefficient or forecast was changed. The `started`
column is now written as int64 explicitly (it was 32-bit on Windows).

**2026-12-13: team balance of availability after FPL's flags, and a flags refresh between forecasts.**
*Finding.* Over the five scored live gameweeks (GW7, 8, 9, 11, 12; every registered player) the full model
under-forecast by 6% (actual / forecast 1.061; FPL's ep_next 1.030). Points per appearance were calibrated (starters
1.009); appearances were not: 1,037 starts predicted against 1,099 observed and 370 substitute appearances
against 441 (3.7 and 4.5 standard deviations). The walk-forward availability model sums to 11.0 starts per
team-match in every development season and on this season's match rows (docs/AVAILABILITY_RESULTS.md). The live
forecast summed to 10.0-10.6, because `apply_flags` zeroes flagged players' chances without passing them to their
team-mates. (Players with FPL status "u", left out of the forecast, held 0.08 starts per team-match.)
*Change (26_forecast.py, `balance`).* For the next gameweek, after the flags, every team-match gets one shift of
the log-odds start:none and one of sub:none, applied to every player not ruled out, so that P(start) sums to 11
and P(sub) to the mean substitute appearances per team-match in earlier five-substitute seasons (4.044 for
2026-27). New gate G7 checks the sums. Later gameweeks are unchanged.
*Evidence, live GW7-12 (2,822 player-gameweeks), current vs balanced:* actual / forecast 1.061 vs 0.999; three-class
availability log loss 0.672 vs 0.662; RMSE 2.222 vs 2.217; rank correlation 0.699 vs 0.699; MAE 1.274 vs 1.308
(MAE favours under-forecasting zero-heavy outcomes); top-10 mean actual 4.04 vs 3.84 (50 player-gameweeks).
Development 2023-24 to 2025-26 (no flags; sums already 11): log loss 0.4549 vs 0.4541. A plain proportional
rescale was rejected: level 0.997 but log loss 0.794 (near-certain starters pushed to the cap).
*Flags refresh (analysis/37_flags_refresh.py, run by auto_refresh.py between forecasts).* When a newer FPL snapshot
before the deadline shows changed status, chance of playing or news, the availability step is re-applied to the
deadline's forecast (model probabilities saved with it, new flags, team balance, full mixture) and written as
`flags_<season>_gw<t>_<snapshot>.json`; the website shows the newest. xP given a start or a substitute appearance
is not recomputed. Archived forecasts are unchanged and the track record still scores the forecast itself
(`forecast_*`), not the flags refreshes. Forecast parquet files now also keep the model's probabilities before
flags and the start and substitute distributions (needed by the refresh).

**2026-12-22: live forecast changed to model v2.**
*What.* On the owner's decision, from gameweek 18 (deadlines from 2026-12-27) the published forecast is made by `analysis/49_forecast_v2.py` instead of `26_forecast.py`
(`pipeline/live_model.txt`). v2 adds to the points model: a substitute indicator and substitute minutes, FPL threat and creativity
shares, more inputs to the bonus ranking, a regularised minutes model, team rates mixed with ratings from the betting odds of
matches already played (never the odds of the match being forecast), and a defensive-contribution model trained on all seasons
under one definition. Availability is the mean of three boosted-tree models. Details: docs/MODEL_V2.md.
*Evidence.* Choices were made on 2019-20 to 2024-25 and confirmed once on 2025-26 by a rule written beforehand
(docs/MODEL_V2_PLAN.md); all three tests passed. 2025-26: RMSE given a start 3.084 to 3.074, availability log loss 0.435 to 0.419,
full expectation (owned by 1% or more) RMSE 2.972 to 2.955. The defensive-contribution model was added after that, using
2025-26, so its gain (hit log loss 0.375 to 0.369; total points within noise) has no clean test yet. 2025-26 had also been scored by
earlier versions of the live model.
*Held out.* No 2026-27 result was used to fit, choose or score v2.
*Gates.* G1-G8 apply by the same rules, computed in v2's own code; G4 checks v2's training inputs. The check of the league
yellow-rate helper is not repeated. Added: market rates near the ratings, and distributions shifted only slightly to the
variance-reduced mean.
*Track record.* It continues across the change. Each gameweek is scored with the forecast published before its deadline, and
the forecast file names its model. Archived forecasts are not remade.

**2026-12-27: early forecasts, published separately.**
*What.* On the owner's decision, while a gameweek is being played the site also offers an early forecast of the next ones, made by v2 from the matches played so far
(`pipeline/early_forecast.py`, docs/EARLY_FORECAST.md). The live forecast stays the default and replaces it once the gameweek is over.
*Gates.* All of v2's gates apply. Matches FPL has finished provisionally count as finished. G2 allows up to two played matches that are not in the team ratings yet, for early
forecasts only; the live forecast's G2 is unchanged. Reason: detailed match data can arrive more than 17 hours after a match.
*Evidence.* docs/HORIZON_RESULTS.md (v1, given a start, development seasons): one gameweek earlier, RMSE 3.0024 against 3.0016 and rank correlation 0.3115 against 0.3139.
Who starts, and v2, were not tested this way; each early forecast is to be compared with the live one for the same deadline.
*Track record.* Not affected: early forecasts are kept in `data/forecasts_early` and are never scored as the published forecast.
