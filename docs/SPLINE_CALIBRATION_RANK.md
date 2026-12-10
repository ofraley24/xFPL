# Spline calibration: full-rank basis (2026-12-10, for review, not adopted)

## Defect
`13_xp_model.cal_design(li, "spline")` built `dmatrix("cr(x, knots=..., ...)")`, which adds an Intercept column.
patsy's `cr()` columns sum to 1, so the 6-column design has rank 5. The Poisson GLM in `fit_calibration` then has
no unique `params`, and `cov` is unidentified along the null direction (1, -1, ..., -1). `simulate_fold` draws the
calibration coefficients from `N(params, cov)`, so a fit that lands on a degenerate solution makes the draws explode.

## Change (`analysis/13_xp_model.py`)
- The spline design is now `cr(...) - 1`: the same 5 cr columns, no intercept (the cr basis already spans the
  constant). Rank 5 of 5. The fitted calibration function is the same function space, so the fit is unchanged.
- New calibration dicts carry `"basis": "full_rank"`. Calibration dicts without that key (every model saved so far)
  are rebuilt with the old 6-column basis (`cal_design(..., intercept=True)`), so their `params` / `cov` still apply.
  `calibration_basis`, including its linear extrapolation beyond the pool's range, follows the same design either way.
- Chosen over converting old pickles: the old path is bit-identical for the live model, whereas converting
  (params' = T params, cov' = T cov T', T = [1 | I]) gives the same distribution of the calibration function but draws
  5 instead of 6 normals per draw, which shifts the random stream for everything simulated after it.

## Evidence (`analysis/35_spline_calibration_check.py`, run on this laptop)
On every saved model's calibration pool (dev 2020-21..2024-25, sealed 2025-26, live 2026-27, goals and assists):
- the pool's log index equals the saved one to 9e-16 (log() rounding, Mac vs Windows);
- rank: old 5/6, new 5/5;
- point calibration factor exp(f(li) - li), new refit vs the saved fit, on the pool's range and 2 log-units below /
  1 above it: max relative difference 6.2e-9 (dev 2020-21 goals), 1.5e-9 (live goals), otherwise <= 2e-10;
- new cov finite and positive definite, largest diagonal 6.0 (dev 2020-21 goals, smallest pool), otherwise <= 0.6;
  |params| <= 9.1. It equals the saved cov mapped onto the new basis (T cov T') to a relative 6.5e-5 or better;
- the old basis refit on this laptop explodes on 3 of 14 fits: dev 2021-22 goals (|params| 1.1e12), dev 2024-25
  goals (6.9e11, cov diagonal 1.2e25), sealed 2025-26 goals (4.0e11). The Mac's saved fits are all benign.

Dev 2024-25 refit from the 2019-20..2023-24 pool, simulated with the saved dev model and `main()`'s random stream
(starters, actual mean 3.245):

| calibration | goals |params| max | goals cov diag max | mean factor goals | mean xP |
|---|---|---|---|---|---|
| saved (Mac, old basis) | 5.58 | 0.313 | 0.976 | 3.336 |
| old basis, refit here | 6.9e11 | 1.2e25 | 0.999 | **55.405** |
| new basis, refit here | 7.73 | 0.451 | 0.976 | 3.335 |

(The new basis draws 5 normals per calibration draw instead of 6, so the rest of the simulation runs on a shifted
random stream: 3.335 vs 3.336 is simulation noise.)

## What changes in forecasts
- **Live 2026-27 forecasts: nothing.** The live model's calibration takes the old 6-column path, bit-identical to
  the committed code (checked on a grid inside and beyond the pool), with params and cov read unchanged from the
  pickle, so `predict_rows` / `simulate_fold` receive identical inputs and, with the same seed, identical outputs.
  The sealed and dev pickles likewise. No archived forecast is touched.
- **Models fitted from now on** (a dev rerun, a new sealed or live model): the same calibration function as before,
  but identified params and a proper cov, so the draws no longer explode and fits agree across machines. Forecast
  differences against an old-basis fit are simulation noise from the shifted random stream (about 0.001 in mean xP
  above), not a model change.
- Dev results still won't reproduce the Mac's to the bit: the random stream shift above, and float differences in
  the inputs across machines.
