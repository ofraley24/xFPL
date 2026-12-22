# Model v2: frozen configuration and confirmation rule

Written 2026-12-22, after the development work and **before any v2 number was computed on 2025-26**.
2026-27 is not used anywhere: `analysis/research/00_freeze.py` removes it from the research copy of the data
(`data/research/snap`), and every research script reads only that copy.

## Frozen configuration
Chosen on development seasons 2019-20..2024-25 (`analysis/48_xp_model_v2.py`, defaults of `Cfg`).
1. **sub** substitute indicator and substitute minutes slope in the goal, assist, conceded and own-goal rates.
2. **ict** FPL threat shares (90, 365 d) for goals; creativity and threat shares (365 d) for assists.
3. **bonus** ranking score also sees minutes, reds, missed penalties, own goals, team rates and lagged influence,
   creativity and threat per 90.
4. **mins** regularised minutes model given a start.
5. **lam** team rates = pi^0.25 x market-lagged^0.75. The market-lagged ratings are fitted to the odds of matches
   already played (half-life 30 days); the odds of the fixture being predicted are not used.
6. **Availability** mean of three boosted-tree models (`analysis/research/33_avail_tune.py`), balanced to 11 starts.
7. **Substitute minutes** drawn from substitutes, with a small bucket model.

## Confirmation on 2025-26 (one run, no changes afterwards)
2025-26 has been scored by earlier versions of the live model, so it is not untouched, but no v2 choice used it.
- **Points given a start:** passes if MSE is below the live model's and gameweek Spearman is not lower.
- **Availability:** passes if the balanced three-class log loss is below the live model's (balanced).
- **Full expectation, players owned by 1% or more:** passes if RMSE is below the live model's (balanced).
All three are reported whatever the result, with gameweek-block bootstrap intervals.
A single season cannot make a gain of the size seen in development (0.3% of MSE given a start) significant.

## Frozen files (SHA-256, first 16 characters)
- `analysis/48_xp_model_v2.py` 4e41133d2e1d8f41
- `analysis/research/05_extra.py` e7366406d9911853
- `analysis/research/33_avail_tune.py` 29f6cc3632eb21e2
- `analysis/research/40_v2_run.py` 5c69af194ea7e60b
- `analysis/research/43_full.py` 99c10198d8db07f4
- `analysis/research/44_full_v2.py` f9e46ecf318efebc
- `analysis/research/lib_team.py` 15b3e16cfcc5bdf0
- `analysis/research/lib_player.py` 8d08406431774a9e
