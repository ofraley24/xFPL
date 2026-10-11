# Archive log (2026-10-11)
Nothing was deleted except `.DS_Store` files and the empty `model_v1/bf_scratch/`.
No git history existed before this date, so these moves are the only record.
The folder `Claude outputs/` was renamed `legacy_scripts/`.

## archive/betting/  (Betfair anytime-scorer / draw / "bottling" project; out of scope for FPL)
bf_paper_recorder, bf_tick_gap, bf_benchmark, bf_benchmark2, bf_match, fd_match,
bottle_* (b365, features, ht, hypotheses, open, recal, search), build_context,
draw_fd_model, draw_fd_stage2, draw_offset_model, draw_offset_predictions.csv,
lay_rule_smooth.json, backing_side_test, holdout_and_interactions,
lambda_conditioned_cutoff, market_bias_search, opportunity_rate, share_evidence,
short_odds_signal, smooth_cutoff, spread_cost, staking_curves, tau_optimisation,
tau_risk_adjusted, evaluate_rebuild, recover_unused_subs, SETUP.md.
Methods worth reusing later (devigged-market offsets, shuffled-label null
controls, discovery/holdout splits) are in bottle_search.py / draw_fd_model.py.

## archive/superseded/
lay_rule_cutoffs.json (-> lay_rule_smooth), minutes_empirical.py and
denominator_impact.py (-> build_minutes_distributions / constrained_minutes),
fetch_lineups_probe.py (one-off schema probe), bottle_search.log,
draw_fd_model.log, club_state_test.log.

## archive/snooker/
Literature note, unrelated to this project.

## Deliberately kept despite looking redundant
model_v1/fit_uncertainty.py + fitted_params_v1_uncertainty.json: input to fit_uncertainty_v2.py.

## Outside the project folder
`~/Downloads/betfair_paper/` (recorder, one month of captures, empty lineups dir)
belongs to the betting project and was not touched.
