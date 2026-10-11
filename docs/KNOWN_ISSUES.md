# Known issues (found in 2026-10-11 audit; to be fixed in the pipeline rebuild)
1. Lost intermediates (scripts reference them, files absent): walk_forward_predictions.csv,
   fitted_params_stage1.json, stage4_* predictions/params/scored CSVs, matches.pkl/.parquet,
   pieces.pkl/.parquet, params_used.json, lineups_resolved.csv, crosswalk CSVs,
   minutes/*.csv, minutes_distributions.json, rebuilt_scorer_predictions.csv, etc.
2. Hard-coded sandbox paths (/home/claude/..., /mnt/user-data/...) and ~/Downloads/... in legacy scripts.
3. `player_layer` is mentioned/imported but the module is missing.
4. Understat data ends 2026-08-31 (20 of 380 EPL 2026/27 matches played).
5. fit_uncertainty_v2 parameters were fit on data including the Stage 4 test period (leakage); do not use for evaluation.
6. Stage 4 is a single split (cutoff 2024-08-01) with no significance tests.
7. Model over-predicts 0-0 (8.95% vs 7.07%), which biases clean-sheet probabilities.
8. Minutes pipeline uses published team sheets (ex-post); FPL decisions are made before team sheets exist.
9. model_v1/README names fitted_params_stage1.json as output of fit_v1.py; file is absent (fitted_params_v1.json exists).
10. System python3 (3.9.6) lacks pandas; use the anaconda interpreter.

## Added 2026-10-11 (data refresh)
11. Understat serves duplicated shot/roster records for some matches (La Liga 2023, 2025, 2026 match 30804; RFPL 2025). Removed in `data/understat_clean/`, logged in `docs/dedup_log.csv`. Use the clean layer for any player/shot-level work. matches/team tables are unaffected.
12. `model_v1/01_build_dataset.py` sorted on date alone (unstable); simultaneous kick-offs were ordered arbitrarily. Content is identical; `pipeline/03` breaks ties explicitly.
13. `walk_forward_predictions.csv` uses hyperparameters fitted on ALL data (in-sample). Descriptive use only; evaluate with stage4_* outputs.
