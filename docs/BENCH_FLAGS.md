# Availability variants scored like FPL Bench (research, report only)

Script: analysis/42_bench_flags.py. Variants from analysis/41_availability_flags.py (after team balance); xP given a start / substitute appearance from the full-xP backtest; development seasons, gameweeks with a snapshot about 24 h before the deadline. 'known' uses the observed availability (a ceiling).

RMSE, owned >= 1%, mean of per-gameweek values (167 gameweeks):

| season   |   rmse_A0 |   rmse_A |   rmse_B |   rmse_C |   rmse_known |
|:---------|----------:|---------:|---------:|---------:|-------------:|
| 2021-22  |    3.0604 |   3.0131 |   3.0104 |   3.0082 |       2.6727 |
| 2022-23  |    3.0168 |   2.9709 |   2.9712 |   2.9694 |       2.7209 |
| 2023-24  |    3.0836 |   3.0257 |   3.0294 |   3.0288 |       2.8186 |
| 2024-25  |    2.8987 |   2.861  |   2.8642 |   2.8635 |       2.6767 |
| 2025-26  |    3.006  |   2.9578 |   2.9603 |   2.9581 |       2.7429 |
| all      |    3.0119 |   2.9642 |   2.9659 |   2.9644 |       2.7311 |

MAE, owned >= 1%:

| season   |   mae_A0 |   mae_A |   mae_B |   mae_C |   mae_known |
|:---------|---------:|--------:|--------:|--------:|------------:|
| 2021-22  |   2.108  |  2.0279 |  2.0263 |  2.0215 |      1.6738 |
| 2022-23  |   2.1052 |  2.0294 |  2.027  |  2.0219 |      1.7735 |
| 2023-24  |   2.11   |  2.0083 |  2.0175 |  2.0126 |      1.7876 |
| 2024-25  |   1.9882 |  1.9255 |  1.9293 |  1.9256 |      1.7167 |
| 2025-26  |   2.1294 |  2.0473 |  2.0546 |  2.0495 |      1.8057 |
| all      |   2.0877 |  2.0066 |  2.0105 |  2.0058 |      1.756  |

Gameweeks with RMSE below A (live today): {'A0': 9, 'B': 73, 'C': 83} of 167.

Free Hit leaderboard: total actual points of the selected squads:

| season   |    A0 |     A |     B |     C |   known |   gameweeks |
|:---------|------:|------:|------:|------:|--------:|------------:|
| 2021-22  |  1884 |  1986 |  1965 |  1992 |    2233 |          27 |
| 2022-23  |  2019 |  2007 |  2014 |  2048 |    2203 |          29 |
| 2023-24  |  2522 |  2534 |  2510 |  2478 |    2674 |          38 |
| 2024-25  |  2443 |  2369 |  2419 |  2414 |    2505 |          35 |
| 2025-26  |  2319 |  2326 |  2347 |  2344 |    2396 |          38 |
| all      | 11187 | 11222 | 11255 | 11276 |   12011 |         167 |

Per gameweek vs A: C mean +0.32 (sd 6.14, n 167), B mean +0.20; C ahead in 46, level 77, behind 44.
