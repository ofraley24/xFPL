# Switching the live forecast to model v2

> **2026-12-28:** superseded: v4 is live from gameweek 18 (`docs/MODEL_V4.md`), so v2 is only the first draft after each gameweek. The site calls v4 "version 2".
> **2026-12-26:** v2 is live for gameweeks 18 and 19, then v4 (`docs/MODEL_V4.md`). The switch file now holds `v2 from 2026-12-27, v4 from 2027-01-02`. From gameweek 20
> v2 still makes the first forecast after each gameweek.

**Approved by the owner 2026-12-22, from gameweek 18.** `pipeline/live_model.txt` holds `v2 from 2026-12-27`: v2 for deadlines on or
after that date, v1 for GW17 (2026-12-26). The date keeps every GW17 run on v1, including the cloud replay of the GW17 bundle.

## What the switch changes
| | v1 | v2 |
|---|---|---|
| Forecast step in `weekly_refresh.py` | `26_forecast.py` | odds fetch, then `49_forecast_v2.py forecast --live` |
| Cloud bundle (`cloud_state.py`) | as before | also `data/models_v2/`, `data/raw/football_data/` |
| Model named in the forecast file (`model.tag`) | `live` | `v2`, or `v2_nolam` without odds |
Unchanged: gates stop publication as before, flags refresh (37), track record (29), Onside CSV, league table, stats, site files.

- A failed v2 gate publishes nothing. It does not fall back to v1: that would hide the failure.
- Odds that cannot be fetched, are malformed, or are over 21 days behind do not stop the forecast: v2 without odds is used.
- `49 --live` refuses to overwrite an archived forecast made by another model from the same snapshot.

## Taking effect
The first refresh after GW17 finishes makes the GW18 forecast with v2 and deploys it.

**Back to v1:** write `v1` in the file, push, and run `auto_refresh.py --force` (always with a fresh snapshot, so no archived file
is overwritten).

## Not covered by the switch
- **Site text and evidence.** The method page describes v1 (its defensive-contribution, minutes, availability and team-strength
  parts), does not mention betting odds, and its validation figures are v1's. `36_score_season_to_date.py` keeps scoring v1.
  These need new text and v2 figures (development and 2025-26 only), or a note that they describe the previous model.
- **Scoring v2 on 2026-27 gameweeks already played.** Not done; that season stays held out. v2 is judged by the track record of
  forecasts made before their deadlines.
- **Next season.** v2 is fitted for 2026-27 (`49_forecast_v2.py fit`), like v1 once a year.

The amendment is in docs/PROTOCOL_AMENDMENTS.md (2026-12-22).

## Tests of the switch (2026-12-22)
The full weekly refresh (no fetching, no elite step) was run in two isolated copies, each holding only the code and the files the
cloud bundle would carry for that switch position. Nothing was published.
(These ran with plain `v1` and `v2` in the switch file; the start date was added afterwards and tested on its own.)
- **v1:** forecast identical to the live one for all 4,640 player-fixtures, 22/22 gates. The switch itself changes nothing.
- **v2:** 21/21 gates; identical to v2 run in the real folder; the 30 other archived forecast files unchanged.
- **After it:** the flags refresh reproduces the v2 forecast when no flag changed (a real flag change was not tried); the Onside CSV and
  the site's data sync read the v2 file. The website was not rendered with it.
- **Odds download:** run for real, 160 of 160 matches, the 150 already held unchanged. A web page instead of data, a shorter file, a
  renamed column and impossible odds are all rejected; an unknown team name leads to the model without odds, 21/21 gates.
- **Guards:** an archived v1 forecast is not overwritten; any other word in the switch file stops the refresh.
- **Not tested:** the cloud shadow run with v2, the deploy itself, and `auto_refresh.py` launching v2 (it calls the same refresh).
- **Seen in both copies:** `47_export_league_table.py` fails because its backtest file is not in the cloud bundle. Not related to v2,
  it does not stop the refresh, and the laptop has the file.
