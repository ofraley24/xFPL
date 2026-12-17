# Odds-implied team xG vs pi-ratings (research experiment, 2026-12-17)

**Question.** Do team goal expectations implied by bookmaker odds predict Premier League goals better than
the model's pi-rating expectations (`xg_for_pi` / `xg_against_pi`), and does a blend help?

**Answer.** At team level, yes, on the development seasons: the odds are better in every season from 2017-18 to 2024-25. The gain
is about 0.010 nats per team-fixture in Poisson log-likelihood and 1.1% in goals RMSE. The 95% CI excludes zero.
A blend adds nothing over the odds alone: the walk-forward weight on the odds is 0.94-1.00.
In the 150 matches of 2026-27 so far the pi-ratings are level with the odds (the difference is inside the noise).
At player level (horizon 1, starters owned by 1% or more) the gain is small and not significant. RMSE moves
from 3.2411 to 3.2387 with the odds plugged in as they are, and to 3.2365 with the odds rescaled to pi's level. See the player backtest section.
Nothing here touches the live pipeline, the forecast gates, `data/forecasts` or the sealed 2025-26 holdout.

Reproduce: `$env:PYTHONUTF8=1; .\.venv\Scripts\python.exe -I analysis\39_odds_team_xg.py` (about 90 s).
Outputs go to `data/analysis/odds_team_xg/` (`matches.csv`, `test_matches.csv`, `results.json`, `run.out`).

## Data
- **Odds**: football-data.co.uk EPL files `E0.csv`, seasons 2016-17 to 2026-27. Downloaded 2026-12-17 with the
  owner's OK to `data/external/odds/football-data/` (git-ignored, untouched; `MANIFEST.sha256`, `RETRIEVED_UTC.txt`).
  2026-27 holds the 150 matches played to date.
- **Prices used**: the market average across bookmakers, 1X2 plus over/under 2.5 goals. To 2018-19 these are the
  `BbAv*` (Betbrain) columns, from 2019-20 the `Avg*` columns. football-data collects them on Friday afternoon for
  weekend games and Tuesday for midweek games, which is close to, and before, the FPL deadline. This is the fair
  comparison. Pinnacle is not used because it has no over/under before 2019-20 and is missing from the 2026-27 file.
- **Closing prices** (`AvgC*`) exist only from 2019-20. They are an upper bound, since they come after the deadline.
- **Pi-ratings**: `data/ratings_eval/fpl_team_fixture_ratings.csv` (from `analysis/17_build_asof_ratings.py`).
  Each played fixture is rated as of its gameweek deadline, with drift settings chosen walk-forward.
- **Join**: season, home team and away team, using the Understat names from `data/crosswalk/team_crosswalk.csv`
  and six name fixes. All 3,570 rated fixtures in the seasons used were matched. Goals are taken from football-data.

## Method
1. **De-margin**: within each market (1X2 and O/U 2.5), normalise the inverse odds to sum to 1 (proportional method).
2. **Implied means**: for each match, find (lam_h, lam_a) that minimise the cross-entropy between the five
   de-margined probabilities (H, D, A, Over, Under) and those of a Dixon-Coles score grid (0-10 goals).
   rho = -0.045 is taken from `data/interim/pre2019/fitted_params_pre2019.json`. That is the parameter set behind
   the ratings. The rho in `model_v1/fitted_params_v1.json` (-0.055) was fitted on data that runs past 2019.
   There are three equations and two unknowns. The largest probability residual is 0.036 (99th percentile 0.021).
3. **Blend**: `log lam = w log lam_odds + (1 - w) log lam_pi`, separately for each side. w comes from a grid of
   0..1 in steps of 0.01 and maximises the Poisson log-likelihood on all development seasons before the test season.
4. **Splits** (PROTOCOL.md section 5): 2016-17 is used for training only. The test seasons are 2017-18 to 2024-25
   and 2026-27. **2025-26, the sealed holdout, is dropped on load: it is neither scored nor used to choose w.**
   The 2026-27 weight comes from 2016-17 to 2024-25.
5. **Scores** are computed per team-fixture (goals scored ~ Poisson(lam)):
   - mean Poisson log-likelihood (LL; higher is better)
   - goals RMSE
   - P(clean sheet) from the Dixon-Coles grid, scored by Brier score, log loss and decile calibration
   Confidence intervals use a block bootstrap that resamples (season, gameweek) blocks, 2,000 draws.

## Results

Poisson LL per team-fixture and clean-sheet Brier score, by test season. w is the walk-forward weight on the odds.

| Season | Matches | w | Mean goals | Mean pi | Mean odds | LL pi | LL odds | LL blend | Brier pi | Brier odds | Brier blend |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2017-18 | 380 | 1.00 | 1.339 | 1.296 | 1.369 | -1.4249 | **-1.4145** | -1.4145 | .1899 | **.1880** | .1880 |
| 2018-19 | 380 | 1.00 | 1.411 | 1.343 | 1.414 | -1.4433 | **-1.4327** | -1.4327 | .1824 | **.1808** | .1808 |
| 2019-20 | 380 | 1.00 | 1.361 | 1.325 | 1.430 | -1.4382 | **-1.4212** | -1.4212 | .1877 | **.1854** | .1854 |
| 2020-21 | 380 | 1.00 | 1.347 | 1.269 | 1.386 | -1.4936 | **-1.4829** | -1.4829 | .1998 | **.1976** | .1976 |
| 2021-22 | 380 | 0.99 | 1.409 | 1.356 | 1.394 | -1.4557 | **-1.4443** | -1.4443 | .1820 | **.1796** | .1796 |
| 2022-23 | 380 | 1.00 | 1.426 | 1.386 | 1.408 | -1.4968 | **-1.4929** | -1.4929 | .1896 | **.1869** | .1869 |
| 2023-24 | 380 | 0.96 | 1.639 | 1.552 | 1.545 | -1.5328 | -1.5237 | **-1.5236** | .1550 | .1551 | **.1550** |
| 2024-25 | 380 | 0.94 | 1.467 | 1.507 | 1.538 | -1.4851 | -1.4732 | **-1.4731** | .1720 | .1707 | .1707 |
| 2026-27 (GW1-15) | 150 | 0.95 | 1.397 | 1.445 | 1.470 | **-1.4906** | -1.4933 | -1.4926 | .1973 | .1967 | **.1966** |

Pooled over all test seasons (3,190 matches, 6,380 team-fixtures):

| | LL | Goals RMSE | CS Brier | CS log loss |
|---|---|---|---|---|
| Pi-ratings | -1.4722 | 1.1829 | .18300 | .5458 |
| Pi, level-corrected walk-forward | -1.4720 | | | |
| Odds (Friday) | -1.4622 | 1.1696 | .18128 | .5415 |
| Blend | **-1.4621** | **1.1695** | **.18126** | **.5415** |

- Odds minus pi: LL **+0.0100** (95% CI +0.0061 to +0.0137). CS Brier **-0.0017** (CI -0.0027 to -0.0008).
- Blend minus odds: LL +0.00005 (CI -0.00005 to +0.00014). No gain.
- 2026-27 alone, odds minus pi: LL -0.0027 (CI -0.0123 to +0.0068). 15 gameweeks are too few to tell either way.
- **The gap is not a level bias.** Over the development seasons, the pi-ratings under-predict total goals by 3.9%
  (the odds by -0.4%). Rescaling pi by that ratio, walk-forward, moves LL only from -1.4722 to -1.4720. The odds'
  edge lies in relative team strength: the correlation of log lam is 0.94, so the two disagree mainly on the
  margins. Plausible sources are line-ups, injuries, managers and transfers, which the pi-ratings cannot see.
- **Clean-sheet calibration by decile** (predicted vs observed, 638 team-fixtures each). The odds are well calibrated
  across the range. The pi-ratings are over-confident at the top: 0.421 vs 0.368 and 0.369 vs 0.334 in the top
  deciles, 0.147 vs 0.114 in the second. Full tables are in `results.json` (`cs_calibration`).
- **Closing upper bound** (2020-21 to 2024-25 plus 2026-27, 2,050 matches, the seasons with a closing-price
  weight): pi -1.4926, Friday odds -1.4841, closing odds -1.4797. Closing minus Friday is +0.0044 (CI +0.0022 to
  +0.0067). About a third more gain is available from prices nearer kick-off, but those come after the FPL deadline.

## Player backtest at horizon 1 (2026-12-17)

Script: `analysis/40_odds_player_backtest.py` (about 8 min). Outputs: `data/analysis/odds_team_xg/player_h1.{json,parquet,out}`.
- **Setup.** The saved walk-forward fold models (`13_xp_model.py`, dev 2019-20 to 2024-25) predict the h = 1
  horizon rows twice, with the seed `24_predict_horizons.py` uses for h = 1:
  - pi: the rows as they are.
  - odds: `xg_for_pi` / `xg_against_pi` replaced by the Friday odds means. The minutes-model features
    `supremacy` and `total_goals` are recomputed from the odds means.
- **A plug-in test, not a retrain.** The components and their spline calibration were fitted on pi lambdas.
- **Paired comparison.** Runs on this machine are bit-identical across repeats, so the difference comes from the
  lambdas alone. 2025-26 is not read.
- **Scoring.** Total-points RMSE over player-fixtures owned by 1% or more at the deadline, as FPL Bench filters.
  Unlike FPL Bench, the rows are **starters only** (`horizon_rows.parquet` holds starts only) and the prediction is
  xP given a start, so these RMSEs are not comparable with FPL Bench's (correction, 2026-12-17; see below).
  Owner share is `selected` / (sum of `selected` in the round / 15).

| | Rows | RMSE pi | RMSE odds | Mean GW RMSE pi | Mean GW RMSE odds | MSE odds - pi (95% CI) | Bias pi | Bias odds |
|---|---|---|---|---|---|---|---|---|
| Owned >= 1% | 30,398 | 3.2411 | **3.2387** | 3.2278 | **3.2254** | -0.016 (-0.049 to +0.016) | -0.009 | -0.001 |
| All rows | 50,160 | 2.9974 | **2.9941** | 2.9855 | **2.9823** | -0.020 (-0.046 to +0.007) | -0.044 | -0.030 |
| Owned >= 1%, level-matched | 30,398 | 3.2411 | **3.2365** | 3.2278 | **3.2229** | -0.030 (-0.064 to +0.004) | -0.009 | -0.021 |
| All rows, level-matched | 50,160 | 2.9974 | **2.9934** | 2.9855 | **2.9813** | -0.024 (-0.050 to +0.004) | -0.044 | -0.051 |

**Level-matched variant** (`--level-matched`, variant 2 of this experiment). Outputs: `player_h1_level.*`.
- **Method.** Before the swap, the odds means for season S are multiplied by k_S = sum of pi means / sum of odds
  means over 2016-17 to S-1. k is 0.936-0.955, the same for both sides of a fixture. The model then gets pi's
  goal level, and the odds supply only relative strength.
- **Effect.** For players owned by 1% or more, RMSE falls by 0.0046 (3.2411 to 3.2365). That is double the
  plug-in gain. It improves on pi in all 6 seasons and in 60% of gameweeks.
  The 95% CI still includes zero.
- **By position.** Defenders gain most (3.104 to 3.092). Goalkeepers are flat (2.841 to 2.843).
- **Calibration.** Expected goals and assists now match the pi run (0.132 and 0.112). Expected clean sheets rise
  from 0.303 to 0.307. Mean xP is 3.712 against an actual 3.692, a bias of -0.021 vs -0.009.

- **Effect.** The odds lower RMSE in 5 of 6 seasons (2023-24 is the exception) and in 53% of gameweeks. The gain
  is -0.0024 RMSE for players owned by 1% or more, which is not significant. By position (owned 1% or more): DEF 3.104 to 3.095, GKP 2.841 to 2.840, MID 3.358 to
  3.359, FWD 3.627 to 3.632.
- **Calibration mismatch caps the plug-in gain.** The odds lambdas are about 3.6% higher than pi's (1.450 vs 1.399).
  The goal and assist calibration was fitted to pi's lower level, so expected goals rise from 0.132 to 0.133
  against an actual 0.124, while clean sheets fall from 0.303 to 0.298. Mean xP moves from 3.701 to 3.692, against
  an actual 3.692.
  The team-level gain (1.1% goals RMSE) mostly washes out at player level. Player error is dominated by minutes
  and individual variance; `e_app` and `e_minutes` barely change.
- **Reproducibility finding (separate from odds).** The pi run on this Windows laptop does not reproduce the stored
  `xp_predictions_dev.parquet` bit for bit. The models and predictions were made on the old Mac. The xP
  correlation is 0.991-0.996, the mean shift under 0.002 and the largest row difference 0.86, with both the
  minutes and the simulation parts affected. `24_predict_horizons.py`'s exact-match check would therefore stop on
  this machine. This script records the drift and stops only if the correlation falls below 0.99 or the mean
  shift exceeds 0.01.

## Recommendation
- **Team level: the odds are clearly better** for the next gameweek, and a blend adds nothing (w is about 0.95-1).
- **Player level: a small gain, not significant.** For players owned by 1% or more, RMSE falls by 0.0024 with the
  plug-in and by 0.0046 level-matched. The level-matched gain is consistent (every season, 60% of gameweeks),
  but its CI includes zero. On this evidence, odds alone do not justify a
  live odds feed. Most player error lies elsewhere, in minutes and line-ups (see the correction below).
- **If pursued, use the level-matched form, or retrain.** Refitting the fold models with odds lambdas as inputs
  (odds exist from 2016-17, the same start as the training rows) is the remaining test. It is a new model
  variant, to be logged as such. 2025-26 stays sealed.
  Adoption would need a dated `PROTOCOL.md` amendment and a new forecast fingerprint. The G1-G8 gates are unchanged.
- Keep the pi-ratings for horizons beyond the next gameweek or so, and as the fallback when odds are missing.
- **Live use needs a live odds source**, for example The Odds API (Premier League h2h and totals, with several
  bookmakers to average). Bookmakers typically list only the next round or two, so horizons beyond about one
  gameweek would stay on pi-ratings. Odds must be snapshotted before each deadline and archived with the forecast,
  as with FPL snapshots, because pre-deadline prices cannot be rebuilt later. A missing or stale price should fall
  back to pi, not stop the forecast.
- **Caveats.**
  - The Friday prices are collected Friday afternoon for weekend games. A deadline a day or more before a rearranged
    midweek fixture can be earlier than that fixture's price.
  - The proportional de-margin ignores the favourite-longshot bias. A Shin or power method may help a little;
    it was not tried.
  - The 2026-27 evidence is 15 gameweeks and inconclusive.

## Correction (2026-12-17): comparison with FPL Bench
Earlier versions of this page said the odds gain was 3-7% of a "0.07 gap to the FPL Bench leaders". That gap was
not like-for-like and is withdrawn. The backtest above scores starters only, with xP given a start. FPL Bench
scores every player owned by 1% or more, including those who do not play, so the comparable prediction is the full
expectation P(start) x xP|start + P(sub) x xP|sub. Re-scored that way on the development seasons (2019-20..2024-25,
`full_xp` predictions with the availability model, owner share = selected / (managers), every registered player):

| Prediction | RMSE | Mean per-GW RMSE |
|---|---|---|
| Full expectation | 2.933 | 2.917 |
| Full expectation, P(start) balanced to 11 per team | 2.931 | 2.916 |
| xP given a start for every player | 3.263 | 3.253 |
| Full expectation with availability known (ceiling) | 2.652 | 2.637 |

RMSE levels differ by season (2.84-3.02 here), so these are not a ranking against FPL Bench's current season.
Knowing who plays would cut RMSE by about 0.28, far more than the odds: availability is the main lever.
