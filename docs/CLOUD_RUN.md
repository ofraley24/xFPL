# Cloud run of the weekly refresh: working set (phase 2, 2026-12-11)

> **2026-12-26:** the cloud replays v1 or v2 only. From gameweek 18 the laptop publishes v4 near the deadline (`docs/MODEL_V4.md`), which the shadow run does not make or check.

Goal: let a cloud runner (GitHub Actions) run `pipeline/weekly_refresh.py` when the laptop cannot, with the gates
(G1-G8) unchanged. This note records what the refresh needs. Nothing here changes the pipeline yet.

## How it was measured
A full copy of `xFPL\` (no `.git`/`.venv`) was put in a scratch folder, and every file's last-access time was set to
2000-01-01 (NTFS last-access updates are on: `fsutil behavior query disablelastaccess` = 2). Then
`weekly_refresh.py --no-fetch --core-insights --no-elite` ran in the copy with the pinned venv: 12.6 min, every gate
passed, nothing written to the real `data\`. Any file whose access or write time moved was used. This catches
native reads (pyarrow) that a Python audit hook would miss.

| Files | Count | Size |
|---|---|---|
| read only | 1189 | 588 MB |
| read or rewritten (incremental state) | 217 | 739 MB |
| not touched | 725 | 1,892 MB |

**Working set: 1,365 files, 1.33 GB, 477 MB as `.tar.gz`.** The untouched 1.9 GB is mostly old experiments in
`data\analysis\` (`before_fixes`, `baseline_*`, `archive_v1`, `horizon_rows*`), unused models and `ratings_check`.

## The working set
- `understat\` (legacy snapshot to 2026-09-01, read in full)
- `data\raw\fpl_api\` (FPL snapshots; the newest full one is used for tables), `data\raw\understat_api\`,
  `data\raw\vaastav\`, `data\raw\fpl_core_insights\` (a git clone; can be re-cloned)
- `data\understat_merged\`, `data\understat_clean\`, `data\fpl\`, `data\crosswalk\` (incremental crosswalk reads its last state)
- `data\ratings\`, `data\ratings_eval\`, `data\ratings_tmp\d0.001_h0.0005\`, `data\interim\` (model_v1 params, pre2019 params, Core-Insights scale)
- `data\models\xp_model_live_2026-27.pkl`, `data\models\availability_live_2026-27.pkl` (26 MB; fitted once per season)
- `data\analysis\`: `master`, `scorer_assist_dataset`, `minutes_dataset`, `xp_predictions_{live,live_todate,sealed,dev}`,
  `xp_horizon`, `availability_predictions`, `availability_horizon_predictions`, `full_xp\full_xp_<season>` (17 files, 265 MB)
- `data\forecasts\` (all archived forecasts: the track record scores them; the runner must never rewrite one)

Not covered by the trace (network steps), from reading the scripts:
- `06_fetch_fpl_live.py`: writes a new `data\raw\fpl_api\<UTC>\`. Public FPL API; the snapshots repo's Actions already reach it.
- `01_fetch_understat.py` / `01c_fill_from_core_insights.py`: `data\raw\understat_api\`, plus a blob-less clone of
  github.com/olbauday/FPL-Core-Insights into `data\raw\fpl_core_insights\repo`.
- `12_fetch_elite_ownership.py`: `data\raw\fpl_elite\` (107 MB cache) and `data\ownership\` (1 MB); about 16k
  requests at 5/s the first time per gameweek.
- `pull_cloud_snapshots.py` (auto_refresh): clones the private `xfpl-snapshots` repo; the runner needs a read token.

## Things a cloud run must handle
- Tracked files it appends to: `docs\fpl_fetch_log.jsonl`, `docs\data_fetch_log.jsonl`, `docs\DATA_QC.md`,
  `docs\FPL_QC.md`, `docs\CROSSWALK_QC.md`. Bring them back to the laptop, or keep them out of the cloud copy's commits.
- Outputs to bring back: the new `data\forecasts\forecast_*` (json and parquet), `stats_*.json`, `track_record.json`,
  `evidence.json`, the new FPL snapshot, and the incremental state above, so the laptop and the cloud stay one history.
- One writer at a time: the cloud copy is the laptop's last successful state. If both run for one deadline, the first
  to finish publishes, and the other must stop before writing a forecast for a deadline that already has one.
- Numerics: Linux vs Windows float differences must stay inside G4's tolerance fingerprint (2026-12-05 amendment).
  This is checked in phase 3 (shadow runs); no gate is loosened for it.
- Runner: Python 3.10.11 with the pinned requirements; about 15 min plus up to 100 min of elite ownership, well within
  the 2,000 free Actions minutes a month.

## Phase 2b: the laptop uploads the working set (built 2026-12-11)
`pipeline/cloud_state.py push` bundles the `MANIFEST` in that script (whole directories where the trace used most of
one: 1,603 files, 1.64 GB, 596 MB as tar.gz, about 2 min) into 95 MB parts and uploads them through wrangler to the
private R2 bucket `xfpl-state`: `state/<UTC>/part*`, `state/<UTC>/manifest.json` (sha256 of each part and of the
tar), then `state/latest.json`. The newest 3 bundles are kept. `cloud_state.py pull <dest>` restores and verifies
the latest one. `auto_refresh.py` pushes after every successful refresh; a failed push is logged
(`data/logs/cloud_state.log`), sets `push_pending` and is retried hourly, and never fails the refresh or the deploy.
A manifest entry that matches nothing fails the push, so a pipeline change that moves files shows up at once.

## Phase 3: shadow runs (built 2026-12-12)
`xfpl-snapshots/.github/workflows/shadow_refresh.yml` checks `state/latest.json` every 3 hours (read-only R2 token in
the repo secrets `R2_ACCESS_KEY_ID`, `R2_SECRET_ACCESS_KEY`). For a bundle not yet shadowed whose deadline is more
than 1.5 h ahead it checks out this repo (public, `understat-standin`), installs `requirements.txt` on Python
3.10.11, restores the bundle, removes FPL snapshots newer than the one the laptop's forecast used, deletes the
laptop's copy of that forecast (kept aside), runs `weekly_refresh.py --no-fetch --core-insights --no-elite` and
compares with `pipeline/compare_forecasts.py` (IDENTICAL / CLOSE: every gate passed and max |xP diff| <= 0.01 /
DIFFERENT). It publishes nothing. Manual `mode=smoke` runs on the data as restored and reports gates only.
The network steps (FPL snapshot, Understat/Core-Insights fetch, elite ownership) are not exercised yet: phase 4.

## Next
Phase 4 (owner's decision after one or two IDENTICAL/CLOSE shadow runs): the cloud job takes a fresh snapshot,
publishes when the site lacks the next forecast, and sends its outputs back. Originally phase 3: an Actions job restores it, runs the refresh and writes its forecast to a separate
place for comparison with the laptop's, publishing nothing, for one or two gameweeks.
