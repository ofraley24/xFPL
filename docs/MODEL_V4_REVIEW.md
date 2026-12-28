# v4 review: forecast_2026-27_gw17_20261225T080004Z

Compared with v3 (forecast_2026-27_gw17_20261225T080004Z). Nothing is scored. Script: analysis/58_compare_v4.py.

- Checks: 33/33 passed; model v4_24; snapshot 27.0 h before the deadline
- GW17, 323 players above 1 point: correlation 0.987, mean absolute change 0.11, mean change +0.003
- Likeliest elevens: 9 of 220 players differ; top 15: 13 of 15 shared
- Later gameweeks: largest change in P(start) 0.000 (should be zero)
- Inputs missing more often than in training: {'c_age': 0.16, 't_mid_sq': 0.23, 't_mid_mp': 0.23, 't_mid_st': 0.23}

## Top 15 by v4, GW17

| player        | team   | opp     |   own % |   flag |   points v3 |   points v4 |   P(start) v3 |   P(start) v4 |
|:--------------|:-------|:--------|--------:|-------:|------------:|------------:|--------------:|--------------:|
| Haaland       | MCI    | NEW (A) |    78.8 |      1 |        5.88 |        5.93 |          0.97 |          0.98 |
| Palmer        | CHE    | COV (A) |    16.8 |      1 |        5.5  |        5.66 |          0.86 |          0.89 |
| B.Fernandes   | MUN    | NFO (H) |    20.7 |      1 |        5.48 |        5.5  |          0.96 |          0.97 |
| Wirtz         | LIV    | HUL (A) |    37.3 |      1 |        5.39 |        5.44 |          0.96 |          0.98 |
| Rogers        | CHE    | COV (A) |    42.3 |      1 |        5.01 |        5    |          0.98 |          0.98 |
| Gabriel       | ARS    | CRY (A) |    31   |      1 |        4.97 |        4.98 |          0.96 |          0.96 |
| Branthwaite   | EVE    | SUN (H) |     2.5 |      1 |        4.93 |        4.96 |          0.96 |          0.97 |
| Tarkowski     | EVE    | SUN (H) |    11.1 |      1 |        4.75 |        4.89 |          0.94 |          0.97 |
| Thiago        | BRE    | IPS (A) |    10.5 |      1 |        4.62 |        4.72 |          0.94 |          0.97 |
| Isak          | LIV    | HUL (A) |    22.3 |      1 |        4.67 |        4.69 |          0.88 |          0.89 |
| De Cuyper     | BHA    | FUL (A) |    55.3 |      1 |        4.58 |        4.66 |          0.92 |          0.94 |
| Gakpo         | LIV    | HUL (A) |     5.6 |      1 |        4.23 |        4.6  |          0.84 |          0.95 |
| Gibbs-White   | NFO    | MUN (A) |    14.7 |      1 |        4.58 |        4.59 |          0.97 |          0.97 |
| Dewsbury-Hall | EVE    | SUN (H) |     6.6 |      1 |        4.55 |        4.55 |          0.98 |          0.98 |
| Jacquet       | LIV    | HUL (A) |     9   |      1 |        4.48 |        4.53 |          0.98 |          0.99 |

## Largest rises

| player       | team   | opp     |   own % |   flag |   points v3 |   points v4 |   P(start) v3 |   P(start) v4 |
|:-------------|:-------|:--------|--------:|-------:|------------:|------------:|--------------:|--------------:|
| Valdimarsson | BRE    | IPS (A) |     0.2 |      1 |        2.75 |        3.69 |          0.69 |          0.94 |
| Lacroix      | CHE    | COV (A) |     3.7 |      1 |        2.29 |        3.11 |          0.42 |          0.62 |
| Hincapie     | ARS    | CRY (A) |     0.8 |      1 |        2.93 |        3.45 |          0.58 |          0.7  |
| Gomez        | LIV    | HUL (A) |     0.1 |      1 |        1.72 |        2.19 |          0.41 |          0.58 |
| Alysson      | AVL    | LEE (H) |     3.9 |      1 |        3.04 |        3.45 |          0.66 |          0.82 |
| Tel          | TOT    | BOU (H) |     0.2 |      1 |        2    |        2.4  |          0.43 |          0.54 |
| Larsson      | FUL    | BHA (H) |     0   |      1 |        1.42 |        1.8  |          0.36 |          0.55 |
| Gakpo        | LIV    | HUL (A) |     5.6 |      1 |        4.23 |        4.6  |          0.84 |          0.95 |
| Maddison     | TOT    | BOU (H) |     1.4 |      1 |        3.5  |        3.84 |          0.79 |          0.88 |
| N.Williams   | NFO    | MUN (A) |     4.2 |      1 |        2.04 |        2.36 |          0.57 |          0.69 |
| I.Sangaré    | NFO    | MUN (A) |     0.2 |      1 |        2.03 |        2.35 |          0.56 |          0.67 |
| Fofana       | CHE    | COV (A) |     0.2 |      1 |        1.49 |        1.81 |          0.33 |          0.42 |

## Largest falls

| player     | team   | opp     |   own % |   flag |   points v3 |   points v4 |   P(start) v3 |   P(start) v4 |
|:-----------|:-------|:--------|--------:|-------:|------------:|------------:|--------------:|--------------:|
| Estêvão    | CHE    | COV (A) |     1   |      1 |        3.84 |        3.15 |          0.68 |          0.48 |
| Mings      | AVL    | LEE (H) |     0.3 |      1 |        2.12 |        1.64 |          0.52 |          0.38 |
| Madueke    | ARS    | CRY (A) |     0.8 |      1 |        3.86 |        3.41 |          0.81 |          0.67 |
| Milenković | NFO    | MUN (A) |     0.7 |      1 |        2.47 |        2.03 |          0.79 |          0.63 |
| Bard       | LEE    | AVL (A) |     0   |      1 |        2.07 |        1.63 |          0.52 |          0.38 |
| Kostoulas  | BHA    | FUL (A) |     5.2 |      1 |        3.15 |        2.79 |          0.73 |          0.59 |
| Munoz      | LIV    | HUL (A) |     0.6 |      1 |        2.76 |        2.39 |          0.47 |          0.35 |
| Schade     | BRE    | IPS (A) |     6.4 |      1 |        3.06 |        2.72 |          0.48 |          0.37 |
| Lacey      | MUN    | NFO (H) |     0.1 |      1 |        0.94 |        0.61 |          0.08 |          0.04 |
| Diomande   | NFO    | MUN (A) |     0.5 |      1 |        2.89 |        2.56 |          0.85 |          0.74 |
| Canvot     | CRY    | ARS (H) |     0.1 |      1 |        1.57 |        1.26 |          0.56 |          0.42 |
| Senesi     | TOT    | BOU (H) |     2.6 |      1 |        1.25 |        0.94 |          0.26 |          0.19 |
