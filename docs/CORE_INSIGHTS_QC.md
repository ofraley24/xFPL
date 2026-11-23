# Core-Insights stand-in for Understat: QC

Written 2026-11-20T20:52Z by analysis/33_core_insights_check.py (Core-Insights commit 22e4c44108).

## 1 Scale factors (fitted on 2024-25)

- player-matches: 11,567 in 380 matches
- npxG: Understat / Core-Insights = **1.127** (player-match corr 0.923)
- xA: Understat / Core-Insights = **1.2813** (player-match corr 0.742)
- penalties: Understat xG 0.761168 each (Opta 0.7884)

## 2 Check on 2025-26 (every match converted, against Understat's own rows; not used for the fit)

| quantity | value |
|---|---|
| team-matches | 760 |
| team shots: ratio Understat / converted | 0.998 |
| team shots: corr | 0.999 |
| team pens: ratio Understat / converted | 1.0 |
| team pens: corr | 1.0 |
| team npxg: ratio Understat / converted | 0.9896 |
| team npxg: corr | 0.906 |
| team npxg: mean abs diff | 0.271 |
| C5 goals from shots (Goal+OwnGoal) == match goals | 1045 vs 1045 |
| player-matches: both / converted only / Understat only | 11487 / 5 / 3 |
| converted rows with a synthetic Understat id (player new to Understat) | 3 |
| player xG: ratio, corr | 0.9902, 0.926 |
| player xA: ratio, corr | 0.9449, 0.734 |
| player time: ratio, corr | 1.0040, 0.997 |
| player starter/substitute agreement | 1.0 |
| player shots agreement (exact) | 0.9963 |
| shots matched on (match, player, minute) | 329 |
| shot X / Y: corr | 0.628 / 0.625 |
| shot X / Y: mean abs diff | 0.036 / 0.057 |
| shot xG (non-penalty, matched): corr | 0.45 |

## 3 Stress test: all of 2025-26 from Core-Insights

Two copies of the pipeline, identical except that copy B replaces every 2025-26 EPL match (380) with the
converted Core-Insights data before rebuilding crosswalk, team ratings, features and the sealed 2025-26
predictions (13_xp_model.py --sealed, trained on seasons up to 2024-25 in both). Live use replaces only
the gameweeks Understat has not published, so this is a far harsher test than the live case.

| arm             |   rows |   mean xP |   mean points |    MAE |   RMSE |   log score |   goals: E/actual |   assists: E/actual |
|:----------------|-------:|----------:|--------------:|-------:|-------:|------------:|------------------:|--------------------:|
| A Understat     |   8360 |    3.6692 |        3.6248 | 2.3688 | 3.0841 |     -2.1426 |            1.0687 |              1.0219 |
| B Core-Insights |   8360 |    3.6711 |        3.6248 | 2.3685 | 3.085  |     -2.1425 |            1.0763 |              1.0372 |

- B minus A, per gameweek (mean, s.e. over 38 gameweeks): MAE -0.0001 (s.e. 0.0020); log score -0.0004 (s.e. 0.0043; higher is better)
- xP, B vs A on the same player-fixture: corr 0.9823, mean abs diff 0.118, 95th percentile abs diff 0.302, mean diff +0.002
- mean abs xP diff by position: {'DEF': 0.12, 'FWD': 0.136, 'GKP': 0.096, 'MID': 0.117}
- Copy B was converted before the own-goal fix in pipeline/core_insights.py (Core-Insights sometimes files an own
  goal as a 'goal' by the defender under the benefiting team; now an OwnGoal row under his own side). On 2025-26
  that touches a handful of the 9,544 shots; the live fill uses the fixed converter (goals reconcile in all 20 matches).
- Run 2026-11-20, 21:14-21:45 UTC, on APFS copies of the repository.
