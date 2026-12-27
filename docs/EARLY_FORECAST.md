# Early forecasts: the next gameweeks while the current one is being played

Status: live since 2026-12-27 (owner's decision; `PROTOCOL_AMENDMENTS.md`).

## What it is
The live forecast waits until FPL confirms every match of a gameweek. From the deadline until then the site has nothing for the
next deadline. `pipeline/early_forecast.py` fills that gap: the morning after each matchday it forecasts the next eight gameweeks from the
matches played so far, with v2 (`analysis/49_forecast_v2.py forecast --early`) and all of its gates.

## Kept separate
| | Live forecast | Early forecast |
|---|---|---|
| Folder | `data/forecasts` | `data/forecasts_early` |
| On the site | `forecast.json`, default everywhere | `early_forecast.json`, shown only when the visitor switches to it on a planning page |
| Track record, flags refresh, v3/v4 runs, Onside export, watchdog | yes | none of them reads it |
| Live scores and projections | measured against it | never |

The site stops offering it as soon as the live forecast is for the same deadline (`xfpl-web/scripts/sync-data.mjs`).

## When
Rules and their reasons are in the docstring of `pipeline/early_forecast.py`; `--check` says what it would do now. At most one attempt every 2 hours,
and a new one only when detailed data have been added. At most two played matches may lack detailed data (shots, line-ups).

**Owner's decision, 2026-12-27:** gate G2 asks for every finished match in the team ratings; for early forecasts it allows up to two to be missing. The first trial that
day was refused because fixtures 166 and 169, played the day before, had no detailed data 17 hours later. The live forecast's G2 is unchanged.

## What differs from the live run
- FPL marks a played match `finished_provisional` until the whole gameweek is confirmed. `--early` counts those as finished, so the gates that ask for
  every finished match cover them too. Only G2 is looser (above).
- Bonus and points can still be corrected by FPL.
- A match without detailed data counts through FPL's minutes, starts and points only. The file's `early` block has the number of matches played and of
  those without detailed data, and the site shows both.
- From gameweek 20 the live model is v4, whose first draft for each deadline is v2, so the early forecast matches that draft, not v4.

## How much is lost
`HORIZON_RESULTS.md`: for v1, given a start, a forecast made one whole gameweek earlier had RMSE 3.0024 against 3.0016 and rank correlation 0.3115
against 0.3139 (development seasons). That does not measure who starts, or v2. To check on live data, compare each early forecast with the
live one for the same deadline (`pipeline/compare_forecasts.py`).

## Known limit
If a gameweek is over but the detailed data of a match is late, the live forecast waits. The league table update, which counts the detailed data, stops when the
gameweek ends, so the last morning's early forecast can stay up until the live one is out.
