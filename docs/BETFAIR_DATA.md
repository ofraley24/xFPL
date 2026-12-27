# Betfair exchange prices: what we hold

Research data for one question: can the goals model beat, or add to, the exchange's anytime-scorer price once line-ups are known?
Nothing in the forecast pipeline reads it. Tests: `BETFAIR_PLAN.md`, results in `BETFAIR_RESULTS.md`.

| Where (all under `data/`, git-ignored) | What |
|---|---|
| `raw/betfair/historic/*.tar`, `MANIFEST.sha256` | Files as downloaded by the owner from historicdata.betfair.com, Basic tier. Never edit. Scorer markets; match odds with over/under 2.5 (all GB football) |
| `raw/betfair/live/YYYY-MM-DD.jsonl.gz` | Our own recordings from 2026-12-29: best 3 back and lay prices each minute (`pipeline/betfair_recorder.py`) |
| `research/betfair/*.parquet`, `build.log` | Tidy Premier League tables, made by `analysis/research/110_betfair_build.py` (about 50 s; run it again after adding a tar file) |

## Tables
| Table | One row per | Main columns |
|---|---|---|
| `markets` | market | season, round, fixture (FPL ids), type, Betfair market and event ids, ko (scheduled, UTC), inplay_min |
| `scorer_prices` | listed player per fixture | element, code, position, `p30` = last price traded by 30 min before kick-off, `age30` = its age in minutes; also 90, 60, 45, 15, 5, 0; result |
| `match_prices` | fixture and cut | h, d, a, over, under; `lam_h`, `lam_a` = implied team goals (method of `39_odds_team_xg.py`); oldest_age |
| `ticks` | pre-match price change | market, sel, min (minutes from scheduled kick-off, negative = before), price |
| `players` | Betfair selection id | name, FPL code, FPL web name |

`result` is the outcome (WINNER, LOSER, REMOVED = did not play, void). It is known only after the match: never an input.

## Coverage
All 380 fixtures of 2024-25 and of 2025-26, and 159 of 2026-27 (to 20 December), have all three markets. 2020-21 to 2023-24 have scorer markets only: 380, 380, 377 and
374 fixtures (six of the nine missing are from 27-28 April 2024).

| Outfield starters | listed | priced at 30 min | traded in the 30 min before that | priced at 5 min |
|---|---|---|---|---|
| 2020-21 | 98.9% | 89.8% | 88.2% | 97.3% |
| 2021-22 | 99.1% | 83.9% | 80.6% | 94.3% |
| 2022-23 | 99.5% | 88.4% | 83.0% | 96.3% |
| 2023-24 | 99.3% | 84.7% | 79.9% | 93.0% |
| 2024-25 | 99.8% | 85.6% | 80.7% | 93.7% |
| 2025-26 | 100% | 88.8% | 85.0% | 95.9% |
| 2026-27 | 100% | 91.2% | 87.0% | 97.3% |

## Checks
- Betfair's settlement agrees with FPL goals for every player who played from 2024-25 on (20,522 rows), and for all but 4 of 60,221 from 2020-21.
- Implied team goals at 30 min correlate 0.998-0.999 with bookmakers' closing odds, and the level is within 1%.
- Match-odds prices exist for every fixture at 30 min; the oldest of the five is usually under 12 min old.

## Limits
- **Last traded price only**: no back or lay price and no volume, so a simulated bet assumes a price that may not have been available.
- Missing prices are not random: a starter without a price at 30 min is mostly an unlikely scorer.
- Cuts count from the **scheduled** kick-off. West Ham v Brentford (2024-25 GW25) began 12 min late.
- Everton v Tottenham (2025-26 GW9): match odds and totals were marked in-play 9 min early, so their 5 and 0 min prices are old.
- Matches from 21 to 27 December 2026 are in neither the downloads nor the recordings.
- 2025-26 is the sealed season and 2026-27 the live test: do not choose or tune anything on either.
