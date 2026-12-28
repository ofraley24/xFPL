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


**2026-12-20: sealed seasons viewed descriptively (form analysis for a Reddit post).**
*What.* On the owner's decision, a descriptive analysis of whether last match's goals or xG predict scoring
(branding/analysis/form_effect.py, outside this repo) used every season of `scorer_assist_dataset.parquet`,
including the sealed 2025-26 and the 2026-27 rows. Midfielders and forwards with 60+ minutes in consecutive
appearances (32,397 rows); observed scoring compared with a logistic baseline on prior non-penalty xG/90.
*What was seen.* Scoring last match raised the observed/expected ratio to 1.067 (vs 0.977 after not scoring);
non-penalty goals only, 1.043 (p 0.046); a 0 npxG last match, 0.903. No model was fitted or tuned on this.
*Consequence.* The holdout is no longer blind to these results. Any later model change motivated by them (a
recent-form, penalty-duty or role-change feature) must say so, and its 2025-26 result is not a clean test of it.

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

**2026-12-26: live forecast changed to model v4 from gameweek 20.**
*What.* On the owner's decision, v2 makes the published forecasts for gameweeks 18 and 19 and v4 (`analysis/57_forecast_v4.py`) from gameweek 20 (deadlines from
2027-01-02), so the change falls at the half of the season. Switch: `pipeline/live_model.txt`. v3 is not published on its own.
*Change.* v4 = v2 with three-competition line-ups, FPL's flags as model inputs and the next matches' own betting odds (v3), and a new model of who starts and comes on
in the next gameweek. This ends v2's rule of never using the odds of the match being forecast. Details: docs/MODEL_V3.md, docs/MODEL_V4.md.
*Publication.* v2 is published after the previous gameweek, replaced by v4 about a day before the deadline and again 5 to 2 hours before it. A forecast is
published only if all its gates pass; otherwise the earlier one stays.
*Evidence.* Design frozen and confirmed once on 2025-26 by a rule written beforehand (docs/MODEL_V4_PLAN.md, docs/MODEL_V4_RESULTS.md): RMSE 3.026 (v2), 3.012 (v3),
2.990 (v4), players owned by 1% or more. Later looks at 2025-26, including the live-input check, are repeats.
*Held out.* No 2026-27 result was used to fit, choose or score v4. It is judged by the track record of forecasts made before their deadlines.
*Track record.* It continues across the change and scores the last forecast before each deadline, so from gameweek 20 the late v4 run. That run knows later team news than
v1's and v2's forecasts did, so part of any improvement over them comes from the timing. FPL's projection at the deadline is the comparison with equal or later news.

**2026-12-27: early forecasts, published separately.**
*What.* On the owner's decision, while a gameweek is being played the site also offers an early forecast of the next ones, made by v2 from the matches played so far
(`pipeline/early_forecast.py`, docs/EARLY_FORECAST.md). The live forecast stays the default and replaces it once the gameweek is over.
*Gates.* All of v2's gates apply. Matches FPL has finished provisionally count as finished. G2 allows up to two played matches that are not in the team ratings yet, for early
forecasts only; the live forecast's G2 is unchanged. Reason: detailed match data can arrive more than 17 hours after a match.
*Evidence.* docs/HORIZON_RESULTS.md (v1, given a start, development seasons): one gameweek earlier, RMSE 3.0024 against 3.0016 and rank correlation 0.3115 against 0.3139.
Who starts, and v2, were not tested this way; each early forecast is to be compared with the live one for the same deadline.
*Track record.* Not affected: early forecasts are kept in `data/forecasts_early` and are never scored as the published forecast.

**2026-12-28: model v4 live from gameweek 18 instead of 20, published as "version 2".**
*What.* On the owner's decision, v4 makes the published forecasts from gameweek 18 (deadline 2026-12-29 18:00 UTC). This replaces the split of 2026-12-26 (v2 for gameweeks 18 and 19).
`pipeline/live_model.txt` holds `v4 from 2026-12-27`. Reason: v4 is the strongest model and nothing was left to be learned by waiting.
*Name.* The site calls it version 2. Code, files, documents and the tags in the forecast files keep v4. What the documents call v2 is then the draft published after each gameweek,
until v4 replaces it about a day before the deadline; it is never meant to be the last forecast, but is if every v4 run fails.
*No change* to the model, its gates, its fit or its schedule. No 2026-27 result was looked at for this decision; v4 has not been scored on 2026-27.
*Track record.* The change of model falls between gameweeks 17 and 18. The note of 2026-12-26 on later team news applies from gameweek 18.

**2026-12-28: defcon and yellow-card models added to v4 from gameweek 18.**
*What.* On the owner's decision, the published "version 2" is v4 with a team x opponent forecast of defensive actions in the defcon model and of yellow cards in the card model
(`analysis/61_forecast_v4dc.py`, docs/MODEL_V4DC.md; tags `v4dc_...`). If that script fails, plain v4 is published. v4's own code and fitted models are unchanged.
*Evidence.* Defcon hits: +157 nats in 2020-21 to 2024-25, +22.1 (+8.0 to +36.7) in 2025-26. Yellow cards: +26.7 (+12.8 to +39.8) and +1.5 (-4.5 to +7.4), so no clear gain in 2025-26.
The defcon form that passed was not the one named in the plan (docs/SUBMODELS_RESULTS.md); 2025-26 has been used before. Expected effect on points is very small.
*Held out.* No 2026-27 result was used to fit, choose or score it.
*Gates.* All of v4's gates apply; five were added (docs/MODEL_V4DC.md), none loosened.
*Track record.* It continues across the change. The backfill of gameweeks 1 to 16 (next entry) is plain v4, without these parts.

**2026-12-28: FPL's own xG stands in for a match without shot data.**
*What.* On the owner's decision, a finished match that FPL-Core-Insights has not detailed 12 hours after kick-off is filled from FPL's player data: xG, xA, goals, assists and minutes as
FPL publishes them (Opta, as Core-Insights), shot counts, chances created and scored penalties estimated (`pipeline/core_insights.py` `fpl_standin`, `01c_fill_from_core_insights.py`).
At most two matches at a time; more, and the refresh stops as before. No gate was loosened: the match is rated, and validation and all forecast gates apply to it.
*Why.* Crystal Palace v Arsenal (gameweek 17) had a score but no shots, which stopped every refresh before gameweek 18's deadline.
*Evidence.* `analysis/63_check_fpl_standin.py`: constants fitted on 2025-26; on the 169 matches of 2026-27 with real shot data, against the real fill: team xG correlation 0.98 (mean 1.71 against 1.69,
mean difference 0.12), team npxG 0.96, team shots 0.89 (12.9 against 13.9), player xA 0.99. Penalties: 28 of 33 found, 10 false.
*Temporary.* Every refresh tries the real data first. While a stand-in is in use, `auto_refresh.py` checks for the real data every hour (logged) and refreshes again if the deadline is over 8 hours away; otherwise the next gameweek's refresh replaces the stand-in.
A stand-in is marked `"standin": "fpl"` in `core_insights_fill.json`. Archived forecasts are not remade.

