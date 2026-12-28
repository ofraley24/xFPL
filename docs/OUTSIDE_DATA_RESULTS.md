# Outside data: results (research only, nothing live)

Design and pass rule fixed beforehand: docs/OUTSIDE_DATA_PLAN.md. Code: analysis/research/70-78. 2026-27 not used.
All figures: injury flags as of 24 h before the deadline for every variant, players owned by 1% or more, gameweek totals.

## Where the error is (70, 2021-22..2024-25; per-match rows, so levels differ from the table below)
RMSE 2.954 (v2); own match odds 2.950 (starters' points only); perfect line-ups 2.724.

## Points MSE against v2 (95% gameweek bootstrap)
| | 2021-22..2024-25 | seasons better | 2025-26 (one run) |
|---|---|---|---|
| learned flags | -0.055 (-0.071, -0.039) | 4/4 | -0.033 (-0.071, +0.000) |
| squad data A (appearances only) | -0.031 (-0.050, -0.013) | 4/4 | -0.033 (-0.063, -0.004) |
| squad data B (with benches) | -0.039 (-0.061, -0.015) | 4/4 | -0.039 (-0.077, -0.005) |
| own match odds | -0.027 (-0.052, -0.002) | 3/4 | -0.013 (-0.051, +0.031) |
| **A + flags + odds** | -0.104 (-0.137, -0.073) | 4/4 | **-0.090 (-0.141, -0.036) pass** |
| **B + flags + odds** | -0.109 (-0.143, -0.078) | 4/4 | **-0.096 (-0.150, -0.040) pass** |

RMSE 3.0542 -> 3.0363 (B, development), 3.0260 -> 3.0101 (B, 2025-26). Availability log loss on 2025-26: 0.4040 -> 0.3897 (A), 0.3855 (B).
Spearman rises (0.517 -> 0.528 on 2025-26). Mean points of the top 10 and NDCG@15 do not move reliably: the gain is mostly in who plays.

## Checks
- Transfermarkt fixtures matched 3,800/3,800; players 99.9% of appearances; starts agree with FPL's in 100%.
- Deleting all line-ups, managers and valuations from a deadline on changes none of the 49 features (3 deadlines, both versions; 78).
- The club's next cup match within 5 days comes from the final fixture list; a late-arranged cup replay could be known slightly early.

## Tried, no use
- Opta event counts (FBref: box touches, key passes, passes into the box, expected assists, set-piece passes, carries, progressive receptions...),
  detailed position, market value and age in the goal and assist models: no reliable gain on 2020-21..2024-25 (76).
- FPL transfers in the last day: availability log loss a further -0.002 or so in 4/4 seasons; left out, depends on running within 24 h.

## Player prices: tested, not used (80-85)
Anytime-scorer and assist prices 24 h before the deadline, US bookmakers (The Odds API), for 793 matches: 2023-24 GW36-38, all of 2024-25 and 2025-26.
99.6% of listings matched to a player; 86% (2024-25) and 96% (2025-26) of outfield starters priced. Baseline: v2's points model with own match odds;
for who starts, squad data + learned flags. Coefficients always from earlier gameweeks. Rule: used only if they help in both seasons.

| | 2024-25 | 2025-26 |
|---|---|---|
| goals: prices instead of the model (log-likelihood, nats) | -21.9 (-33.4, -10.5) | -15.0 (-27.8, -1.9) |
| goals: 30% prices, 70% model | -2.3 (-5.8, +1.4) | +0.0 (-4.0, +4.0) |
| assists: 30% prices, 70% model | +1.8 (-4.1, +7.3) | +3.6 (-0.6, +8.1) |
| starters' points MSE, fitted blend | +0.060 (+0.026, +0.100) | +0.003 (-0.014, +0.020) |
| who starts, log loss (version A) | +0.0003 (-0.0006, +0.0013) | +0.0009 (-0.0006, +0.0025) |

Price and model rank starters almost identically (Spearman 0.95). Little-history players (under 450 minutes): no clear gain, 114 and 213 starts only.
Assists show a small gain in both seasons, too small to change points. Prices are for a player who plays, carry the bookmaker's margin, and are not closing prices.

## Sources
| source | status |
|---|---|
| dcaribou/transfermarkt-datasets (CC0) | used; updates paused since July 2026, so line-ups after that need FPL-Core-Insights (cup and European player minutes; no bench list) |
| football-data.co.uk | past odds used; fixtures.csv has upcoming odds, collected Friday by 17:00 and Tuesday by 13:00 UK time |
| FBref release (worldfootballR_data) | tested, no use |
| The Odds API | anytime-scorer and assist prices bought and tested, no use (below); player prices start in May 2024, not May 2023 as its docs suggest |
| Betfair historical data | free basic tier needs an account; scorer markets not confirmed |
| Sports Mole predicted line-ups | on almost every match for years, but its terms forbid copying or downloading without written consent: not collected |
| Guardian, OddsPortal, Transfermarkt sites | robots rules exclude machine-learning use, past seasons and crawlers respectively: not used |

## Before it could go live
Live inputs: Core Insights cup minutes, a player match-up for this season's new players (values and detailed positions stop in July 2026), next-fixture odds.
The gain assumes flags and odds from about a day before the deadline, so the forecast must be re-run then, not only after the previous gameweek.

## Betting simulation (86-87)
Goals model against anytime-scorer prices 24 h before the deadline, bets void if the player does not play. Primary test fixed beforehand (v2, best of up to
7 US books, edge above 5%, 2025-26): 553 bets, return -14.7% (95% -41.2% to +13.7%); 2024-25: 403 bets, -5.6% (-29.4% to +17.4%).
Betting every priced player returns -39% at the best price and about -50% at the median price: the margin is far larger than the model's advantage.
Not tested: exchange prices, closing prices, UK books.

## Built as v3
Built for review 2026-12-24 with only the inputs available live: docs/MODEL_V3.md. Scripts 88-89 score that version.
