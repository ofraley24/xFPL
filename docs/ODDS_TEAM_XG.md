# Odds-implied team xG vs pi-ratings (research experiment, 2026-12-17)

**Question.** Do team goal expectations implied by bookmaker odds predict Premier League goals better than
the model's pi-rating expectations (`xg_for_pi` / `xg_against_pi`), and does a blend help?

**Answer.** Yes, on the development seasons: the odds are better in every season from 2017-18 to 2024-25. The gain
is about 0.010 nats per team-fixture in Poisson log-likelihood and 1.1% in goals RMSE. The 95% CI excludes zero.
A blend adds nothing over the odds alone: the walk-forward weight on the odds is 0.94-1.00.
In the 150 matches of 2026-27 so far the pi-ratings are level with the odds (the difference is inside the noise).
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

## Recommendation
- **Worth taking into the player model, for the next gameweek only.** Use odds-implied (lam_h, lam_a) as the team
  goal means for the next gameweek, in place of the pi values. A blend is not worth its complexity, since w is
  about 0.95-1. Keep the pi-ratings for later horizons and as the fallback when odds are missing.
- **Size of the prize.** The odds improve team-goal RMSE by about 1.1% and clean-sheet Brier by about 1%. Team goals
  feed player goals, assists, clean sheets and goals conceded, but much of the player-level error (minutes,
  shares) is untouched. So expect a fraction of the 0.07 FPL Bench gap (about 2.99 vs 2.92), not all of it.
- **Test it before adopting it.** Run the player backtest (`analysis/24_predict_horizons.py` / `25_score_horizons.py`)
  on the development seasons with odds-based team means at horizon 1, scored on players owned by 1% or more as FPL
  Bench does. The historic odds from this experiment are enough for that. 2025-26 stays sealed.
  Adoption would be a model change, which needs a dated `PROTOCOL.md` amendment and a new forecast fingerprint.
  The G1-G8 gates are unchanged.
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
