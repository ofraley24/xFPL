# v2 review: forecast_2026-27_gw17_20261222T122518Z

Two forecasts from the same FPL snapshot; no 2026-27 results are scored. Script: analysis/50_compare_v2.py.

- File structure identical to the live forecast: True; same players: True
- Gates: 21/21; model v2, fitted 2026-12-22T15:58:12+00:00

## Probable starters, GW17, mean given a start

|                |    DEF |    FWD |    GKP |    MID |    all |
|:---------------|-------:|-------:|-------:|-------:|-------:|
| xp live        |  3.425 |  3.98  |  3.52  |  3.745 |  3.623 |
| xp v2          |  3.431 |  3.969 |  3.509 |  3.702 |  3.604 |
| e_goals live   |  0.046 |  0.331 |  0.001 |  0.138 |  0.107 |
| e_goals v2     |  0.047 |  0.328 |  0.001 |  0.14  |  0.108 |
| e_assists live |  0.063 |  0.121 |  0.008 |  0.153 |  0.103 |
| e_assists v2   |  0.065 |  0.118 |  0.009 |  0.149 |  0.101 |
| p_cs live      |  0.244 |  0.264 |  0.257 |  0.266 |  0.257 |
| p_cs v2        |  0.245 |  0.262 |  0.261 |  0.262 |  0.255 |
| e_bonus live   |  0.197 |  0.503 |  0.25  |  0.313 |  0.279 |
| e_bonus v2     |  0.189 |  0.512 |  0.233 |  0.32  |  0.279 |
| e_dc live      |  0.254 |  0.006 |  0     |  0.145 |  0.162 |
| e_dc v2        |  0.266 |  0.006 |  0     |  0.129 |  0.159 |
| e_minutes live | 85.902 | 79.503 | 89.652 | 80.015 | 83.095 |
| e_minutes v2   | 85.632 | 79.167 | 89.545 | 79.577 | 82.76  |

Agreement on full expected points, GW17, players above 1 point (323): correlation 0.977, mean absolute difference 0.18
Substitute minutes: live 23.1, v2 19.0

## Top 15 by v2 full expected points, GW17

| player      | team   | pos   | opp     |   live |   v2 |   change |   P(start) live |   P(start) v2 |   given start live |   given start v2 |
|:------------|:-------|:------|:--------|-------:|-----:|---------:|----------------:|--------------:|-------------------:|-----------------:|
| Haaland     | MCI    | FWD   | NEW (A) |   5.92 | 6.02 |     0.1  |            0.97 |          0.96 |               6.08 |             6.21 |
| Wirtz       | LIV    | MID   | HUL (A) |   4.94 | 5.64 |     0.69 |            0.97 |          0.97 |               5.07 |             5.77 |
| B.Fernandes | MUN    | MID   | NFO (H) |   5.48 | 5.49 |     0.01 |            0.96 |          0.96 |               5.69 |             5.69 |
| Palmer      | CHE    | MID   | COV (A) |   4.95 | 5.35 |     0.4  |            0.81 |          0.87 |               5.82 |             5.92 |
| Rogers      | CHE    | MID   | COV (A) |   4.58 | 4.98 |     0.4  |            0.97 |          0.98 |               4.68 |             5.06 |
| Gabriel     | ARS    | DEF   | CRY (A) |   5.07 | 4.87 |    -0.2  |            0.95 |          0.95 |               5.32 |             5.1  |
| Isak        | LIV    | FWD   | HUL (A) |   4.5  | 4.86 |     0.36 |            0.9  |          0.9  |               4.85 |             5.25 |
| Tarkowski   | EVE    | DEF   | SUN (H) |   4.79 | 4.79 |     0    |            0.94 |          0.95 |               5.05 |             5.03 |
| Branthwaite | EVE    | DEF   | SUN (H) |   4.59 | 4.71 |     0.11 |            0.96 |          0.96 |               4.78 |             4.87 |
| Anthony     | BRE    | MID   | IPS (A) |   4.43 | 4.6  |     0.17 |            0.87 |          0.92 |               4.9  |             4.87 |
| Gibbs-White | NFO    | MID   | MUN (A) |   4.65 | 4.59 |    -0.06 |            0.97 |          0.96 |               4.78 |             4.75 |
| Thiago      | BRE    | FWD   | IPS (A) |   4.5  | 4.58 |     0.08 |            0.91 |          0.94 |               4.81 |             4.79 |
| Gakpo       | LIV    | MID   | HUL (A) |   4    | 4.58 |     0.58 |            0.87 |          0.89 |               4.39 |             4.98 |
| Szoboszlai  | LIV    | MID   | HUL (A) |   4.27 | 4.51 |     0.25 |            0.93 |          0.92 |               4.52 |             4.81 |
| Jacquet     | LIV    | DEF   | HUL (A) |   4.27 | 4.51 |     0.24 |            0.97 |          0.97 |               4.39 |             4.64 |

Of the live top 15, 11 are in v2's top 15.

## Largest rises

| player       | team   | pos   | opp     |   live |   v2 |   change |   P(start) live |   P(start) v2 |   given start live |   given start v2 |
|:-------------|:-------|:------|:--------|-------:|-----:|---------:|----------------:|--------------:|-------------------:|-----------------:|
| Estêvão      | CHE    | MID   | COV (A) |   3.2  | 4.03 |     0.83 |            0.6  |          0.72 |               4.46 |             4.96 |
| Saliba       | ARS    | DEF   | CRY (A) |   1.1  | 1.82 |     0.72 |            0.24 |          0.4  |               4    |             4.22 |
| Wirtz        | LIV    | MID   | HUL (A) |   4.94 | 5.64 |     0.69 |            0.97 |          0.97 |               5.07 |             5.77 |
| Gakpo        | LIV    | MID   | HUL (A) |   4    | 4.58 |     0.58 |            0.87 |          0.89 |               4.39 |             4.98 |
| Kostoulas    | BHA    | FWD   | FUL (A) |   2.64 | 3.1  |     0.46 |            0.63 |          0.73 |               3.45 |             3.77 |
| Tonali       | TOT    | MID   | BOU (H) |   2.7  | 3.15 |     0.45 |            0.83 |          0.9  |               3.16 |             3.45 |
| Doku         | MCI    | MID   | NEW (A) |   3.45 | 3.86 |     0.42 |            0.76 |          0.78 |               4.17 |             4.58 |
| Welbeck      | CHE    | FWD   | COV (A) |   2.65 | 3.06 |     0.42 |            0.64 |          0.69 |               3.56 |             3.82 |
| Van Hecke    | TOT    | DEF   | BOU (H) |   3.21 | 3.61 |     0.41 |            0.88 |          0.93 |               3.6  |             3.88 |
| Mac Allister | LIV    | MID   | HUL (A) |   3.36 | 3.76 |     0.4  |            0.86 |          0.9  |               3.78 |             4.08 |
| Rogers       | CHE    | MID   | COV (A) |   4.58 | 4.98 |     0.4  |            0.97 |          0.98 |               4.68 |             5.06 |
| Palmer       | CHE    | MID   | COV (A) |   4.95 | 5.35 |     0.4  |            0.81 |          0.87 |               5.82 |             5.92 |

## Largest falls

| player       | team   | pos   | opp     |   live |   v2 |   change |   P(start) live |   P(start) v2 |   given start live |   given start v2 |
|:-------------|:-------|:------|:--------|-------:|-----:|---------:|----------------:|--------------:|-------------------:|-----------------:|
| Davis        | IPS    | DEF   | BRE (H) |   1.38 | 0.59 |    -0.8  |            0.53 |          0.21 |               2.51 |             2.65 |
| Damsgaard    | BRE    | MID   | IPS (A) |   2.89 | 2.2  |    -0.69 |            0.55 |          0.44 |               4.24 |             4.01 |
| Valdimarsson | BRE    | GKP   | IPS (A) |   3.24 | 2.56 |    -0.68 |            0.8  |          0.63 |               4.03 |             3.89 |
| Coyle        | HUL    | DEF   | LIV (H) |   1.68 | 1.06 |    -0.62 |            0.65 |          0.55 |               2.3  |             1.64 |
| Burn         | NEW    | DEF   | MCI (H) |   2.08 | 1.5  |    -0.59 |            0.61 |          0.51 |               3.3  |             2.77 |
| Gyökeres     | ARS    | FWD   | CRY (A) |   1.86 | 1.28 |    -0.58 |            0.19 |          0.1  |               4.82 |             4.49 |
| Ajayi        | HUL    | DEF   | LIV (H) |   2.89 | 2.39 |    -0.5  |            0.97 |          0.97 |               2.99 |             2.46 |
| Egan         | HUL    | DEF   | LIV (H) |   2.72 | 2.23 |    -0.49 |            0.89 |          0.84 |               3.01 |             2.59 |
| Barkley      | AVL    | MID   | LEE (H) |   1.82 | 1.34 |    -0.49 |            0.19 |          0.15 |               4    |             3.65 |
| Buendía      | AVL    | MID   | LEE (H) |   2.76 | 2.28 |    -0.48 |            0.51 |          0.39 |               4.26 |             3.96 |
| Senesi       | TOT    | DEF   | BOU (H) |   1.78 | 1.3  |    -0.47 |            0.42 |          0.28 |               3.75 |             3.89 |
| Foden        | MCI    | MID   | NEW (A) |   2.07 | 1.62 |    -0.45 |            0.21 |          0.15 |               4.43 |             4.1  |

## Eight-gameweek totals, top 15 by v2

| player        | team   | position   |   live |   v2 |   change |
|:--------------|:-------|:-----------|-------:|-----:|---------:|
| Haaland       | MCI    | FWD        |   45.4 | 43.6 |     -1.8 |
| B.Fernandes   | MUN    | MID        |   37.9 | 38.6 |      0.7 |
| Wirtz         | LIV    | MID        |   36   | 38.2 |      2.2 |
| Palmer        | CHE    | MID        |   33.3 | 36   |      2.6 |
| Gabriel       | ARS    | DEF        |   36.6 | 35.5 |     -1.1 |
| Gibbs-White   | NFO    | MID        |   35.5 | 34.9 |     -0.5 |
| Rogers        | CHE    | MID        |   32.6 | 34.8 |      2.1 |
| Calvert-Lewin | LEE    | FWD        |   32   | 33.4 |      1.3 |
| Barnes        | NEW    | MID        |   32.5 | 32.9 |      0.3 |
| Hill          | BOU    | DEF        |   32.9 | 32.5 |     -0.4 |
| Muharemović   | LEE    | DEF        |   31.6 | 32.5 |      0.9 |
| Groß          | BHA    | MID        |   32   | 32.4 |      0.4 |
| Isak          | LIV    | FWD        |   30.6 | 31.6 |      1   |
| De Cuyper     | BHA    | DEF        |   31.8 | 31.3 |     -0.6 |
| Ødegaard      | ARS    | MID        |   28.9 | 30.9 |      2   |

## Clean-sheet chances and expected goals, GW17

| match   |   home CS live |   home CS v2 |   away CS live |   away CS v2 | goals live   | goals v2   |
|:--------|---------------:|-------------:|---------------:|-------------:|:-------------|:-----------|
| AVL-LEE |          0.285 |        0.287 |          0.237 |        0.249 | 1.53-1.28    | 1.48-1.28  |
| EVE-SUN |          0.367 |        0.39  |          0.197 |        0.229 | 1.62-0.97    | 1.51-0.95  |
| FUL-BHA |          0.199 |        0.216 |          0.364 |        0.34  | 1.01-1.56    | 1.15-1.55  |
| IPS-BRE |          0.126 |        0.156 |          0.368 |        0.337 | 1.13-2.27    | 1.18-1.91  |
| TOT-BOU |          0.251 |        0.278 |          0.275 |        0.246 | 1.34-1.4     | 1.49-1.32  |
| HUL-LIV |          0.182 |        0.124 |          0.357 |        0.404 | 1.08-1.72    | 0.99-2.12  |
| NEW-MCI |          0.188 |        0.155 |          0.308 |        0.312 | 1.3-1.79     | 1.27-1.94  |
| COV-CHE |          0.186 |        0.159 |          0.273 |        0.312 | 1.5-1.88     | 1.27-1.91  |
| MUN-NFO |          0.262 |        0.297 |          0.216 |        0.208 | 1.73-1.47    | 1.67-1.26  |
| CRY-ARS |          0.118 |        0.12  |          0.413 |        0.424 | 0.95-2.25    | 0.93-2.14  |
