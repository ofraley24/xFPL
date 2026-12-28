# v4dc review: forecast_2026-27_gw17_20261226T065343Z

Compared with v4 from the same snapshot (v4_last against v4dc_last). A replay made after the deadline from inputs cut at it, not a real forecast. Nothing is scored. Script: analysis/62_compare_v4dc.py.

- Checks: 38/38 passed. P(start) identical: True
- GW17, 200 outfield players likely to start: defcon chance changes by 0.023 on average (mean -0.002, -0.12 to +0.14); 27 move by over 5 points
- Points: mean absolute change 0.070, largest 0.41; top 15 shared 13 of 15
- By position, mean defcon chance v4 -> v4dc: DEF 0.278 -> 0.275, FWD 0.006 -> 0.006, MID 0.135 -> 0.133
- Later gameweeks: mean absolute change in the defcon chance 0.020
- Both forecasts are simulated separately: differences of about 0.03 in the chance and 0.1 in points can be simulation noise

## Largest rises, GW17

| player     | team   | opp     | pos   |   team actions here |   behind his rate |   defcon if he starts, v4 |   v4dc |   points v4 |   points v4dc |
|:-----------|:-------|:--------|:------|--------------------:|------------------:|--------------------------:|-------:|------------:|--------------:|
| Silva      | BOU    | TOT (A) | DEF   |                  65 |                56 |                      0.54 |   0.68 |        3.64 |          3.98 |
| Diop       | IPS    | BRE (H) | DEF   |                  57 |                54 |                      0.31 |   0.38 |        2.36 |          2.43 |
| Khusanov   | MCI    | NEW (A) | DEF   |                  44 |                42 |                      0.25 |   0.32 |        3.14 |          3.19 |
| Hill       | BOU    | TOT (A) | DEF   |                  65 |                58 |                      0.65 |   0.72 |        3.92 |          4.06 |
| Elvedi     | LEE    | AVL (A) | DEF   |                  59 |                55 |                      0.36 |   0.42 |        3.22 |          3.34 |
| Scott      | BOU    | TOT (A) | MID   |                 108 |               101 |                      0.33 |   0.39 |        2.34 |          2.35 |
| Truffert   | BOU    | TOT (A) | DEF   |                  65 |                58 |                      0.24 |   0.3  |        3.15 |          3.35 |
| Mendy      | HUL    | LIV (H) | DEF   |                  63 |                61 |                      0.6  |   0.66 |        3.07 |          3.23 |
| Van Hecke  | TOT    | BOU (H) | DEF   |                  51 |                49 |                      0.3  |   0.35 |        3.75 |          3.69 |
| Herrington | HUL    | LIV (H) | DEF   |                  63 |                61 |                      0.39 |   0.45 |        1.74 |          1.84 |
| Tielemans  | MUN    | NFO (H) | MID   |                  94 |                87 |                      0.2  |   0.25 |        2.28 |          2.37 |
| Gvardiol   | MCI    | NEW (A) | DEF   |                  44 |                42 |                      0.1  |   0.15 |        3.77 |          3.64 |

## Largest falls

| player   | team   | opp     | pos   |   team actions here |   behind his rate |   defcon if he starts, v4 |   v4dc |   points v4 |   points v4dc |
|:---------|:-------|:--------|:------|--------------------:|------------------:|--------------------------:|-------:|------------:|--------------:|
| Lacroix  | CHE    | COV (A) | DEF   |                  49 |                60 |                      0.51 |   0.39 |        3.01 |          2.8  |
| Struijk  | BHA    | FUL (A) | DEF   |                  50 |                60 |                      0.32 |   0.2  |        3.72 |          3.45 |
| Canvot   | CRY    | ARS (H) | DEF   |                  60 |                67 |                      0.47 |   0.36 |        1.53 |          1.36 |
| Jacquet  | LIV    | HUL (A) | DEF   |                  46 |                54 |                      0.41 |   0.3  |        4.52 |          4.11 |
| Khalaili | CRY    | ARS (H) | DEF   |                  60 |                66 |                      0.42 |   0.31 |        1.84 |          1.72 |
| Richards | CRY    | ARS (H) | DEF   |                  60 |                64 |                      0.6  |   0.51 |        2.93 |          2.63 |
| Mfuni    | COV    | CHE (H) | DEF   |                  54 |                62 |                      0.4  |   0.31 |        2.8  |          2.62 |
| Thomas   | COV    | CHE (H) | DEF   |                  54 |                59 |                      0.64 |   0.57 |        3.23 |          3.08 |
| Torp     | COV    | CHE (H) | MID   |                  88 |                98 |                      0.22 |   0.15 |        2.58 |          2.4  |
| Hincapie | ARS    | CRY (A) | DEF   |                  44 |                50 |                      0.32 |   0.25 |        3.35 |          3.44 |
| Anderson | MCI    | NEW (A) | MID   |                  83 |                90 |                      0.44 |   0.37 |        4.06 |          3.96 |
| Mingueza | CRY    | ARS (H) | DEF   |                  60 |                71 |                      0.26 |   0.2  |        2.02 |          1.84 |
