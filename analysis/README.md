# Script map

**LIVE**: run by the scheduled tasks. **BASE**: not run directly any more, or once a season, but imported by a live script: do not move or "clean up".
Everything else is run by hand or is a finished study.

## Live forecast chain
| Script | Role |
|---|---|
| `01`, `06`, `12`, `17` | LIVE. Feature tables, the master table, team ratings as of each deadline |
| `26_forecast.py` | LIVE for v1 (to GW17). BASE for all later models: snapshot reading, flags, team balance, gates, file writing |
| `48_xp_model_v2.py`, `49_forecast_v2.py` | LIVE from GW18 as the first draft after each gameweek. `49 --live` writes the published file; without it, a review file. BASE for v3 and v4 |
| `51_squad_v3.py`, `52_forecast_v3.py` | LIVE as part of v4 (GW18 on); v3 alone is review only |
| `56_squad_v4.py`, `57_forecast_v4.py` | LIVE from GW18, published by `../pipeline/publish_v4.py` |
| `61_forecast_v4dc.py`, `62_compare_v4dc.py` | 61 is LIVE from GW18: v4 plus the defcon and yellow-card models, run by `v3_review.py`, which falls back to 57 (`../docs/MODEL_V4DC.md`). 62 compares it with plain v4 |
| `37_flags_refresh.py` | LIVE between refreshes for v1 and v2; leaves v4 alone |
| `13_xp_model.py`, `30_availability.py`, `31_full_xp.py` | BASE. v1's models; 13 also holds shared simulation code |
| `08_split_half_eb.py`, `21_regression_check.py`, `22_build_horizon_rows.py` | BASE, though they look like old studies: 13 loads 08; 26 loads 21 and 22 |
| `15_evaluate_xp.py`, `25_score_horizons.py` | BASE for the same reason: `28_export_evidence.py` loads both at every refresh |
| `research/lib_team.py` | BASE: v2 loads it. `research/92_flag_features.py`: v4 loads it. `research/43_full.py`: used when v3 is fitted |
| `27`, `28`, `29`, `36`, `38`, `47` | LIVE. Stats sheet, evidence, track record, season-to-date score (still scores v1), league table and its export |

Before moving or renaming any script, search for its file name in `analysis/` and `pipeline/`: scripts load each other by path, so an editor's import check will not see it.

## Fitted by hand, once a season
`10` rating hyperparameters · `13 --live`, `30` v1 · `49 fit` v2 · `52 fit points`, `52 fit avail` v3 · `55_fit_v4.py` v4 (needs `C:\xfpl\research-venv`)

## Checks and comparisons, run by hand
`18` leakage audit · `21` regression check of v1's output · `23` audit of the horizon rows · `33_core_insights_check` Understat stand-in · `63_check_fpl_standin` FPL xG as stand-in for a match without shots · `50`, `53`, `58` compare v2, v3, v4
with the model before · `45` FPL Bench

## Finished studies
| Scripts | Question | Result |
|---|---|---|
| `02`-`05`, `07`, `08`, `14`, `16` | How v1's parts were chosen (`08` is also BASE, above) | `docs/XP_EVALUATION.md` |
| `15` (also BASE), `19`, `20` | v1's calibration and its over-prediction of top players | `docs/HIGH_END_RESULTS.md` |
| `22`, `25` (also BASE), `24` | Accuracy 1-8 gameweeks ahead | `docs/HORIZON_RESULTS.md` |
| `32` | Against FPL's own projection in 2025-26 | `docs/EP_NEXT_2025-26.md` |
| `33_backfill_fingerprint` | One-off after the move to Windows | `docs/PROTOCOL_AMENDMENTS.md`, 2026-12-05 |
| `35` | Full-rank spline calibration | open: `docs/SPLINE_CALIBRATION_RANK.md` |
| `39`, `40` | Bookmaker odds | `docs/ODDS_TEAM_XG.md` |
| `41`, `42_bench_flags`, `44` | Flags, transfers, injury history | `docs/AVAILABILITY_FLAGS_RESULTS.md`, `docs/DROPPED_RESULTS.md` |
| `42_penalty_takers`, `43`, `46` | Penalties, goal conservation, set pieces | `docs/INDEX.md` |
| `54` | Rest-of-season projections | `docs/SEASON_PROJECTION_RESULTS.md` |

Two numbers are used twice (`33`, `42`): give the full name. `09`, `11` and `34` do not exist.

## `research/`
The experiments behind v2 (`00`-`69`), v3 (`70`-`90`) and v4 (`91`-`103`), with `lib_player.py` and `lib_team.py`. They read a frozen copy of the data without 2026-27
(`00_freeze.py`). `110_betfair_build.py` tidies the Betfair prices, 2026-27 included (`../docs/BETFAIR_DATA.md`); `130_betfair_paper.py` scores the 2026-27 paper test and logs every back and lay on offer (run by hand after a refresh; its rule file is frozen); `111`-`118`, `123`-`129`, `131` and `betfair_lib.py` test the model against them (`../docs/BETFAIR_RESULTS.md`). `120` gives upper bounds for what is left in v4; `121`, `122` probe availability in gameweeks 2-8 (`../docs/FUTURE_WORK.md`). `132`-`139` are the match-event sub-models: corners, defensive volume, cards, bonus (`../docs/SUBMODELS_RESULTS.md`; set PYTHONPATH to this folder). **Live code loads three files from here** (table above), so this folder cannot be archived as a whole.

## `../pipeline/`
| Script | Role |
|---|---|
| `auto_refresh.py`, `weekly_refresh.py`, `v3_review.py`, `publish_v4.py`, `live_model.py` + `live_model.txt`, `table_update.py`, `early_forecast.py` | LIVE. Orchestration (see `../CLAUDE.md`) |
| `betfair_recorder.py` (+ `setup_`, `run_`, `register_*.ps1`) | RESEARCH data, own scheduled task. Betfair exchange prices before kick-off; nothing in the forecast reads them |
| `01`, `01c`, `02`, `02b`, `03`, `05`, `06`, `08`, `09`, `10`, `core_insights.py`, `config.py` | LIVE. Data layer |
| `12_fetch_elite_ownership.py`, `export_onside_csv.py`, `pull_cloud_snapshots.py`, `cloud_state.py` | LIVE. Side outputs and the cloud copy |
| `compare_forecasts.py` | Used by the cloud shadow run |
| `11_pi_ratings_to_fpl.py` | BASE, loaded by `17` and `38`; needs `../model_v1/pi_rating_model.py` |
| `07`, `11_fetch_ep_next_archive.py`, `13_build_hist_flags.py`, `run_all.py` | By hand: history and a full rebuild |
| `register_*.ps1`, `run_*.ps1`, `backup_*.ps1` | Task Scheduler |
| `04_run_model_v1.py` (local), `run_fpl_snapshot.sh` | Unused. The second is the Mac version, with Mac paths |
