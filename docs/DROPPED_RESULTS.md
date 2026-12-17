# Injured or dropped: results

Plan (written before any run): docs/DROPPED_PLAN.md. Script: analysis/44_injured_vs_dropped.py.

**H (early run): ADOPTED** (below A0 in every development season: True; calibrated: True; target group better: True).

**CH (late runs): REPLACES C** (below C in every development season and target: True; calibrated: True; target group not worse: True).

Early run, log loss after balance:

| season   |   ll_A0 |   ll_H |   rows |
|:---------|--------:|-------:|-------:|
| 2021-22  |  0.4995 | 0.4981 |  25447 |
| 2022-23  |  0.4871 | 0.4856 |  26505 |
| 2023-24  |  0.4467 | 0.4419 |  29725 |
| 2024-25  |  0.4831 | 0.4795 |  27283 |
| 2025-26  |  0.4354 | 0.4315 |  29747 |
| 2026-27  |  0.5163 | 0.5128 |   9950 |

Late runs, log loss after balance:

|   target_h | season   |   ll_C |   ll_CH |   rows |
|-----------:|:---------|-------:|--------:|-------:|
|         24 | 2021-22  | 0.4605 |  0.4544 |  18278 |
|         24 | 2022-23  | 0.4395 |  0.4328 |  21391 |
|         24 | 2023-24  | 0.3936 |  0.3855 |  29523 |
|         24 | 2024-25  | 0.437  |  0.4276 |  25134 |
|         24 | 2025-26  | 0.3932 |  0.3857 |  29641 |
|         24 | 2026-27  | 0.4721 |  0.4584 |   9899 |
|         48 | 2021-22  | 0.4682 |  0.4611 |  19497 |
|         48 | 2022-23  | 0.4447 |  0.438  |  21092 |
|         48 | 2023-24  | 0.4014 |  0.3939 |  29482 |
|         48 | 2024-25  | 0.444  |  0.4349 |  25126 |
|         48 | 2025-26  | 0.4009 |  0.393  |  29629 |
|         48 | 2026-27  | 0.4799 |  0.4675 |   9890 |

Target group (7+ starts in last 10, a non-start in last 4), development: H 0.7248 vs A0 0.7304 (11,398 rows); CH 0.6366 vs C 0.6511 (20,431 rows).

Calibration, pooled development after balance:

|          |   mean predicted |   observed |   slope |
|:---------|-----------------:|-----------:|--------:|
| H start  |           0.3014 |     0.3014 |  1.0699 |
| H sub    |           0.1005 |     0.1043 |  1.0321 |
| CH start |           0.2991 |     0.299  |  1.0812 |
| CH sub   |           0.101  |     0.1044 |  1.0251 |

Early run, P(start) by fixtures not started while fit in the last 4 (all rows, development):

| fit_nostart4   |   rows |   observed |    A0 |     H |   ll_A0 |   ll_H |
|:---------------|-------:|-----------:|------:|------:|--------:|-------:|
| 0              |  68878 |      0.377 | 0.379 | 0.376 |   0.326 |  0.322 |
| 1              |  15895 |      0.483 | 0.461 | 0.466 |   0.745 |  0.741 |
| 2              |  12301 |      0.324 | 0.326 | 0.331 |   0.776 |  0.773 |
| 3-4            |  41633 |      0.101 | 0.105 | 0.106 |   0.509 |  0.507 |

Early run, P(start) by fixtures not started while fit in the last 4 (target group, development):

| fit_nostart4   |   rows |   observed |    A0 |     H |   ll_A0 |   ll_H |
|:---------------|-------:|-----------:|------:|------:|--------:|-------:|
| 0              |   4099 |      0.586 | 0.569 | 0.551 |   0.632 |  0.621 |
| 1              |   5401 |      0.67  | 0.641 | 0.646 |   0.753 |  0.751 |
| 2              |   1548 |      0.512 | 0.509 | 0.52  |   0.874 |  0.872 |
| 3-4            |    350 |      0.337 | 0.354 | 0.369 |   0.891 |  0.883 |

Late run (24 h), P(start) by fixtures not started while fit in the last 4 (development):

| fit_nostart4   |   rows |   observed |     C |    CH |   ll_C |   ll_CH |
|:---------------|-------:|-----------:|------:|------:|-------:|--------:|
| 0              |  61669 |      0.371 | 0.359 | 0.368 |  0.262 |   0.254 |
| 1              |  14046 |      0.481 | 0.461 | 0.474 |  0.677 |   0.668 |
| 2              |  10788 |      0.329 | 0.345 | 0.342 |  0.733 |   0.728 |
| 3-4            |  37464 |      0.102 | 0.125 | 0.107 |  0.494 |   0.487 |

Coverage: share of rows with an unknown flag among non-starts in the last 4:

| season   |   share |
|:---------|--------:|
| 2021-22  |   0.089 |
| 2022-23  |   0.025 |
| 2023-24  |   0.008 |
| 2024-25  |   0.094 |
| 2025-26  |   0.004 |
| 2026-27  |   0.005 |

FPL Bench-style, 24 h, development (167 gameweeks): RMSE owned >= 1% C 2.9644, CH 2.9579; Free Hit points C 11276, CH 11369 (CH - C per gameweek mean +0.56, sd 3.73).

2026-27 GW15, early run: players with P(start) > 0.6 (A0) and 3+ non-starts in the last 4:

| web_name   |   fit_nostart4 |   flag_nostart4 |   unk_nostart4 |   A0b_start |   Hb_start |   outcome (1 start, 2 sub, 0 none) |
|:-----------|---------------:|----------------:|---------------:|------------:|-----------:|-----------------------------------:|
| Castagne   |              3 |               0 |              0 |       0.602 |      0.604 |                                  2 |
| Dasilva    |              3 |               0 |              0 |       0.789 |      0.792 |                                  1 |
| Florentino |              3 |               0 |              0 |       0.641 |      0.645 |                                  1 |
| Giles      |              2 |               1 |              0 |       0.722 |      0.751 |                                  1 |
| Semenyo    |              0 |               3 |              0 |       0.647 |      0.709 |                                  1 |
| Greaves    |              3 |               0 |              0 |       0.708 |      0.705 |                                  1 |
| Thiago     |              0 |               3 |              0 |       0.794 |      0.835 |                                  1 |
