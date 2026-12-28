# v4dc: the defcon and yellow-card models in "version 2"

Part of the live model ("version 2" on the site) from gameweek 18, on the owner's decision of 2026-12-28 (`PROTOCOL_AMENDMENTS.md`). v4dc = v4 (`MODEL_V4.md`) with two
inputs from team x opponent models. Everything else is v4's. Forecast files carry the tag `v4dc_24` or `v4dc_last`. Evidence: `SUBMODELS_RESULTS.md` and below.

| Part | Where |
|---|---|
| Fit, check, forecast | `analysis/61_forecast_v4dc.py`; models in `data/models_v4dc` (fitted once a season, never by the weekly run) |
| Live runs | `pipeline/v3_review.py` runs `61 ... forecast --live` -> `data/forecasts_v4`, published by `publish_v4.py` |
| If it fails | `57_forecast_v4.py` makes plain v4 (tag `v4_...`) from the same snapshot; the line "made without" is in `data/logs/v3_review.log` |
| Review copy, comparison with plain v4 | the same command without `--live` -> `data/forecasts_v4dc`; `analysis/62_compare_v4dc.py` -> `MODEL_V4DC_REVIEW.md` |

The draft after each gameweek (`49_forecast_v2.py`) and the early forecasts do **not** have these parts.

## What is new
- **Defcon, volume**: forecast defensive actions of his team in this match (team attack x opponent defence, per action type, half-life 200 days). Coefficients 0.75 (defenders), 0.64 (others).
- **Defcon, seen**: his team's actions in the matches behind his own 200-day rate. -1.15 and -0.86. Together: is this match busier than the ones his rate comes from?
- **Yellow cards**: forecast yellow cards of his team in this match (same method, half-life 400 days, FPL's counts). 0.51.

Each fitted three times, for the three kinds of team rates v4 uses (own odds, past odds, pi ratings). All eight gameweeks are covered.

## Checks (`61 check`; each season fitted on the earlier ones)
| | Development | 2025-26 |
|---|---|---|
| Defcon hits | +157 nats, 5/5 seasons (`SUBMODELS_RESULTS.md`) | +22.1 (+8.0, +36.7); log loss 0.3702 -> 0.3673. Defenders only; midfielders 0.3422 -> 0.3427 |
| Yellow cards | +26.7 (+12.8, +39.8), 4/5 seasons | +1.5 (-4.5, +7.4); 0.4173 -> 0.4172 |

- Yellow cards went in by a rule written before the check with FPL's counts: total gain in 2020-21 to 2024-25 and no loss in 2025-26. The gain is very small.
- Live input path against the training inputs, 2025-26 GW20 with everything later removed: equal (2e-9) for 699 players.
- Extra gates: counts present for 97% of finished matches, a forecast for every row, volumes 0.5-1.8 times the league level, team yellows 0.7-4 a match, mean defcon chance 0.05-0.40.
- Defenders' defcon hits stay about 11% above predicted, as before.
- Expected gain in points MSE per starter about 0.005-0.012: too small to see in a few gameweeks. Judge on the log loss of defcon hits.
- Gameweek 17 replayed in live mode in a throw-away copy (`data/forecasts_v4dc/test`; made after the deadline, not a real forecast): 38/38 checks and `publish_v4.py`'s own checks pass, start chances
  identical to plain v4. For 200 likely starters: defcon chance moves by 0.023 on average (27 by over 0.05), yellow-card chance by 0.014, points by 0.07 (at most 0.41), part of it simulation noise.
