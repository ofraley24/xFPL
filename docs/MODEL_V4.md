# Model v4 (live from gameweek 18 of 2026-27; "version 2" on the site)

Built 2026-12-25. v4 = v3 with a new model of who starts and comes on in the **next** gameweek. Points per appearance, odds and later gameweeks are v3's.
Owner's decision 2026-12-28: v4 from GW18 (deadline 2026-12-29), called version 2 on the site. It replaces the decision of 2026-12-26 to wait until GW20.
Design: docs/MODEL_V4_PLAN.md (frozen). Evidence: docs/MODEL_V4_RESULTS.md.

| Part | Script |
|---|---|
| Fits the squad networks and the availability models on seasons before 2026-27 and exports them (research environment) | analysis/55_fit_v4.py |
| Same models and inputs in the pinned environment: plain numpy, live sources | analysis/56_squad_v4.py |
| Forecast: runs v3 unchanged, then replaces next-gameweek P(start) and P(sub) | analysis/57_forecast_v4.py |
| Live from gameweek 18 with the defcon and yellow-card models added | analysis/61_forecast_v4dc.py, `MODEL_V4DC.md` |
| Comparison with v3 | analysis/58_compare_v4.py -> docs/MODEL_V4_REVIEW.md |
| Schedule | pipeline/v3_review.py (task "xFPL v3 review") |

Two versions: **last** (the frozen design; snapshot 1.5 to 12 h before the deadline) and **24** (day-old information, line-up-only network).

## Live sources
- Flags, transfers, ownership: our own FPL snapshots. For past gameweeks of 2026-27 before 11 October, when ours start, the public archive
  Randdalf/fplcache. Only flags and transfers are read from it, as player history before the deadline; no 2026-27 forecast has been scored.
- Line-ups: league from FPL, cups and Europe from FPL-Core-Insights, earlier seasons from the Transfermarkt-derived CC0 dataset (to June 2026).
- Players who left the game are kept in the team's ranks and sums, as in training; the forecast itself does not list them.

## Checks of the live code (2025-26, models fitted without it)
- Network inputs equal the research ones for 760 team matches; numpy equals PyTorch (4e-7) and LightGBM (3e-9).
- Flag, transfer and injury-history inputs equal the research ones for 3 deadlines in both versions.
- With line-ups rebuilt from the live sources, points MSE against v3, players owned by 1% or more:

| | research inputs | live inputs |
|---|---|---|
| v4 last | -0.136 (-0.191, -0.082) | **-0.109 (-0.166, -0.059)** |
| v4 24 | -0.082 (-0.118, -0.048) | -0.057 (-0.093, -0.023) |

  The loss comes mainly from cups: the 2025-26 feed has no FA Cup and 40 undated cup matches. Removing cup matches from the research data moves the network's
  output as much. The 2026-27 feed has had every cup match so far; watch the FA Cup from January. These are repeat looks at 2025-26, not a new confirmation.

## Review runs
Hourly task; each stage once, up to 4 tries. `day`: after v3's final run, on its snapshot. `late`: 5 to 2 hours before the deadline, on a new light FPL snapshot.
**The late run is the one v4 is to be judged on**, and the laptop has to be on for it. Log: data/logs/v3_review.log, details in data/logs/v4_forecast.log.
Unregister with `pipeline/register_v3_review.ps1 -Unregister` (stops v3's runs too).

## How it is published (from GW18)
`pipeline/live_model.txt` holds `v4 from 2026-12-27`. For each deadline from GW18:
1. The refresh after the previous gameweek publishes **v2**, as now, so there is a forecast days ahead. v4 needs a snapshot at most 96 h old and learned its flags a day out.
2. The `day` run replaces it with v4 about a day before the deadline.
3. The `late` run replaces that 5 to 2 hours before the deadline. This is the last forecast, so it is the one the track record scores.

`pipeline/publish_v4.py` copies a v4 forecast into data/forecasts only if every gate passed and nothing newer is there, then deploys. It never overwrites
an archived forecast. If a run fails, the site keeps what it has (v4 day, else v2) and a failed late run shows a notification.
- `37_flags_refresh.py` leaves a v4 forecast alone: its flags are model inputs. Between the two runs the site's flags do not move.
- `weekly_refresh.py` does not put v2 back over a published v4 when FPL's final data trigger a second refresh.
- The laptop has to be on, with the task "xFPL v3 review" registered. The cloud runner makes v2 only,
  so a published v4 forecast is not uploaded until the next refresh (else the shadow comparison would report a false difference). If FPL's final data trigger a
  second refresh after the `day` run, that upload does carry v4 and one shadow run will say DIFFERENT: expected, not a fault.
- **Back to v2:** write `v2` in live_model.txt. If v4 is already on the site for that deadline, also run `auto_refresh.py --force`.

## Still open
- The old method-page draft (branch method-page-v2 of xfpl-web) describes the v2 of these documents. The How it works page replaced it.
- Refit once a year: 55 needs the research environment C:\xfpl\research-venv and the season-end line-up dataset.
