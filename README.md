# FPL expected-points (xP) model

Goal: predict Fantasy Premier League points per player per gameweek by
(1) estimating fixture strength separately for attack and defence,
(2) fitting a separate model for each FPL scoring mechanism,
(3) combining them into xP (and a full points distribution).

The research design, hypotheses, evaluation metrics and leakage rules are
fixed in `PROTOCOL.md`. Read that first.

## Layout
| path | contents |
|---|---|
| `PROTOCOL.md` | research questions, data, splits, metrics, leakage rules |
| `understat/` | raw Understat exports, 6 leagues, 2014-2026 (git-ignored; integrity via `understat_MANIFEST.sha256`) |
| `model_v1/` | dual pi-rating -> Dixon-Coles match model (fixture strength) + Stage 4 evaluation |
| `legacy_scripts/` | retained scripts from earlier work: minutes pipeline, ID crosswalk, scorer model, game-state analysis, season ingest, FPL fetch. To be refactored into a pipeline. |
| `archive/` | out-of-scope or superseded work (see `docs/ARCHIVE_LOG.md`) |
| `docs/` | archive log, known issues |

## Environment
`~/anaconda3/bin/python` (3.10.9). See `requirements.txt`.
Verify raw data: `cd understat && shasum -a 256 -c ../understat_MANIFEST.sha256`

## Status (2026-10-11)
Match/fixture-strength model exists and is evaluated on 1X2 only. No FPL data
ingested, no per-mechanism models, no xP. Many legacy scripts depend on
intermediate files that were lost; see `docs/KNOWN_ISSUES.md`.

## Pipeline (`pipeline/`, run with `.venv/bin/python`)
| step | script | output |
|---|---|---|
| 01 | `01_fetch_understat.py` | `data/raw/understat_api/` JSON cache; `docs/data_fetch_log.jsonl` |
| 02 | `02_merge_understat.py` | `data/understat_merged/` (snapshot + refreshed seasons, legacy schema) |
| 02b | `02b_clean_understat.py` | `data/understat_clean/` (upstream duplicates removed; `docs/dedup_log.csv`) |
| 05 | `05_validate_data.py` | `docs/DATA_QC.md` (102 checks) |
| 03 | `03_build_matches.py --source legacy\|merged` | `data/interim/<source>/model_v1/matches_unified.csv` |
| 04 | `04_run_model_v1.py --source ...` | walk-forward predictions, Stage 4 outputs (hours) |

`run_all.py` chains them. `--source legacy` re-runs the model on the frozen
2026-09-01 snapshot to check the pipeline reproduces `model_v1/STAGE4_RESULTS.md`.
