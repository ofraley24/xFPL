# v3 review: forecast_2026-27_gw17_20261224T080003Z

Two forecasts from the same FPL snapshot; nothing is scored. Script: analysis/53_compare_v3.py.

- Gates: 25/25; model v3
- Own odds: 10 matches; cup matches this season: 88; players without squad history: 31 of 580
- GW17, 325 players above 1 point: correlation 0.979, mean absolute change 0.15, mean change -0.008
- Later gameweeks: largest change in xP given a start 0.488, in P(start) 0.000 (should be simulation noise and zero)

## Top 15 by v3, GW17

| player        | team   | opp     |   own % |   points v2 |   points v3 |   change |   P(start) v2 |   P(start) v3 |   given start v2 |   given start v3 |
|:--------------|:-------|:--------|--------:|------------:|------------:|---------:|--------------:|--------------:|-----------------:|-----------------:|
| Haaland       | MCI    | NEW (A) |    78.8 |        6.05 |        5.88 |    -0.18 |          0.96 |          0.97 |             6.25 |             6.07 |
| Palmer        | CHE    | COV (A) |    16.8 |        5.35 |        5.5  |     0.15 |          0.87 |          0.86 |             5.91 |             6.16 |
| B.Fernandes   | MUN    | NFO (H) |    20.5 |        5.5  |        5.48 |    -0.02 |          0.96 |          0.96 |             5.71 |             5.67 |
| Wirtz         | LIV    | HUL (A) |    37.3 |        5.59 |        5.39 |    -0.2  |          0.97 |          0.96 |             5.72 |             5.55 |
| Rogers        | CHE    | COV (A) |    42.2 |        4.98 |        5.01 |     0.02 |          0.98 |          0.98 |             5.07 |             5.09 |
| Gabriel       | ARS    | CRY (A) |    30.9 |        4.84 |        4.97 |     0.13 |          0.95 |          0.96 |             5.06 |             5.16 |
| Branthwaite   | EVE    | SUN (H) |     2.4 |        4.79 |        4.93 |     0.13 |          0.96 |          0.96 |             4.96 |             5.09 |
| Tarkowski     | EVE    | SUN (H) |    11.1 |        4.74 |        4.75 |     0.01 |          0.95 |          0.94 |             4.97 |             5.04 |
| Isak          | LIV    | HUL (A) |    22.7 |        4.79 |        4.67 |    -0.12 |          0.9  |          0.88 |             5.18 |             5.08 |
| Thiago        | BRE    | IPS (A) |     9.9 |        4.67 |        4.62 |    -0.05 |          0.94 |          0.94 |             4.88 |             4.85 |
| Gibbs-White   | NFO    | MUN (A) |    14.9 |        4.48 |        4.58 |     0.1  |          0.96 |          0.97 |             4.66 |             4.72 |
| De Cuyper     | BHA    | FUL (A) |    55.1 |        4.56 |        4.58 |     0.01 |          0.9  |          0.92 |             5.01 |             4.92 |
| Dewsbury-Hall | EVE    | SUN (H) |     6.7 |        4.6  |        4.55 |    -0.06 |          0.98 |          0.98 |             4.7  |             4.62 |
| Anthony       | BRE    | IPS (A) |     0.5 |        4.63 |        4.51 |    -0.12 |          0.92 |          0.91 |             4.9  |             4.82 |
| Mbeumo        | MUN    | NFO (H) |    11.2 |        4.21 |        4.5  |     0.28 |          0.82 |          0.87 |             4.84 |             4.99 |

14 of 15 are also v2's.

## Largest rises

| player     | team   | opp     |   own % |   points v2 |   points v3 |   change |   P(start) v2 |   P(start) v3 |   given start v2 |   given start v3 |
|:-----------|:-------|:--------|--------:|------------:|------------:|---------:|--------------:|--------------:|-----------------:|-----------------:|
| Lacroix    | CHE    | COV (A) |     3.7 |        1.08 |        2.29 |     1.21 |          0.2  |          0.42 |             4.46 |             4.68 |
| Murillo    | NFO    | MUN (A) |     1.7 |        1.84 |        2.67 |     0.83 |          0.49 |          0.77 |             3.61 |             3.4  |
| McAtee     | NFO    | MUN (A) |     0.1 |        0.52 |        1.21 |     0.69 |          0.09 |          0.23 |             3.72 |             3.67 |
| Damsgaard  | BRE    | IPS (A) |     0.3 |        2.21 |        2.89 |     0.68 |          0.44 |          0.61 |             4.07 |             4.11 |
| Okafor     | LEE    | AVL (A) |     0.7 |        0.7  |        1.38 |     0.67 |          0.12 |          0.23 |             3.42 |             3.33 |
| Fofana     | CHE    | COV (A) |     0.2 |        0.9  |        1.49 |     0.59 |          0.18 |          0.33 |             3.84 |             3.86 |
| Smith Rowe | FUL    | BHA (H) |     0.1 |        0.29 |        0.87 |     0.57 |          0.05 |          0.12 |             2.96 |             2.9  |
| E.Le Fée   | SUN    | EVE (A) |     1.6 |        0.58 |        1.1  |     0.53 |          0.12 |          0.16 |             3.53 |             3.55 |
| João Pedro | CHE    | COV (A) |    25   |        3.26 |        3.77 |     0.51 |          0.53 |          0.66 |             4.76 |             4.82 |
| Calafiori  | ARS    | CRY (A) |    38.2 |        1.45 |        1.89 |     0.44 |          0.28 |          0.35 |             4.42 |             4.53 |
| Martinez   | MUN    | NFO (H) |     0.8 |        0.32 |        0.75 |     0.43 |          0.08 |          0.18 |             3.02 |             3.16 |
| Larsson    | FUL    | BHA (H) |     0   |        0.81 |        1.23 |     0.42 |          0.16 |          0.29 |             2.69 |             2.65 |

## Largest falls

| player      | team   | opp     |   own % |   points v2 |   points v3 |   change |   P(start) v2 |   P(start) v3 |   given start v2 |   given start v3 |
|:------------|:-------|:--------|--------:|------------:|------------:|---------:|--------------:|--------------:|-----------------:|-----------------:|
| Gudmundsson | LEE    | AVL (A) |     0.2 |        1.76 |        0.85 |    -0.92 |          0.57 |          0.27 |             2.97 |             2.92 |
| Burn        | NEW    | MCI (H) |     0.8 |        1.06 |        0.34 |    -0.72 |          0.36 |          0.11 |             2.79 |             2.83 |
| Mazraoui    | MUN    | NFO (H) |     0.3 |        2.32 |        1.7  |    -0.62 |          0.64 |          0.49 |             3.45 |             3.24 |
| Rudoni      | COV    | CHE (H) |     4   |        2.89 |        2.35 |    -0.55 |          0.64 |          0.52 |             4.32 |             4.21 |
| Stach       | LEE    | AVL (A) |     1.3 |        1.89 |        1.43 |    -0.46 |          0.43 |          0.34 |             3.63 |             3.53 |
| Netz        | NFO    | MUN (A) |     0   |        1.54 |        1.11 |    -0.43 |          0.5  |          0.35 |             2.67 |             2.57 |
| Tel         | TOT    | BOU (H) |     0.2 |        2.41 |        2    |    -0.4  |          0.55 |          0.43 |             3.67 |             3.68 |
| Merino      | ARS    | CRY (A) |     0.3 |        1.59 |        1.19 |    -0.4  |          0.18 |          0.12 |             4.06 |             4.14 |
| Hincapie    | ARS    | CRY (A) |     0.7 |        3.32 |        2.93 |    -0.39 |          0.64 |          0.58 |             4.94 |             4.72 |
| J.Timber    | ARS    | CRY (A) |     1.6 |        2.5  |        2.12 |    -0.38 |          0.46 |          0.38 |             4.75 |             4.74 |
| Maeda       | IPS    | BRE (H) |     0.1 |        1.95 |        1.58 |    -0.37 |          0.55 |          0.41 |             2.91 |             2.84 |
| Affengruber | FUL    | BHA (H) |     0.3 |        3.39 |        3.05 |    -0.35 |          0.95 |          0.94 |             3.56 |             3.21 |

## Expected goals, GW17

| match   | v2        | v3        |
|:--------|:----------|:----------|
| AVL-LEE | 1.47-1.28 | 1.51-1.2  |
| COV-CHE | 1.27-1.91 | 1.16-2.06 |
| CRY-ARS | 0.93-2.14 | 0.91-2.2  |
| EVE-SUN | 1.51-0.95 | 1.54-0.92 |
| FUL-BHA | 1.15-1.55 | 1.11-1.68 |
| HUL-LIV | 0.99-2.12 | 1.02-2.1  |
| IPS-BRE | 1.18-1.91 | 1.12-1.94 |
| MUN-NFO | 1.67-1.26 | 1.72-1.28 |
| NEW-MCI | 1.27-1.94 | 1.29-1.91 |
| TOT-BOU | 1.49-1.32 | 1.55-1.3  |
