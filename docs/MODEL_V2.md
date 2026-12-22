# Model v2: results (live from gameweek 18 of 2026-27)

Frozen configuration and pass rules: docs/MODEL_V2_PLAN.md. Code: analysis/48_xp_model_v2.py, analysis/research/.
Development 2019-20..2024-25, walk-forward; 2025-26 scored once after freezing. 2026-27 is not used anywhere.

## Pre-set rules on 2025-26: all three pass
| | live | v2 | difference (95% CI) |
|---|---|---|---|
| Given a start: RMSE | 3.0841 | 3.0738 | MSE -0.063 (-0.103 to -0.013) |
| Given a start: gameweek Spearman | 0.2029 | 0.2155 | |
| Availability log loss (balanced) | 0.4354 | 0.4186 | -0.0169 (-0.0202 to -0.0141) |
| Full expectation, owned >= 1%: RMSE | 2.9717 | 2.9551 | MSE -0.098 (-0.144 to -0.050) |

2025-26 had been scored by earlier live versions, so it is not a pristine season; no v2 choice used it.

## Development
| | live | v2 | difference (95% CI) | seasons better |
|---|---|---|---|---|
| Given a start: RMSE | 2.9981 | 2.9935 | MSE -0.028 (-0.050 to -0.005) | 6/6 |
| Availability log loss (balanced) | 0.4882 | 0.4720 | -0.0162 (-0.0176 to -0.0149) | 6/6 |
| Full expectation, owned >= 1%: RMSE | 2.9155 | 2.8992 | MSE -0.095 (-0.122 to -0.071) | 6/6 |

About three quarters of the full-expectation gain (-0.070 of -0.095) comes from the availability model.

## Defects found in the live model
1. Goals, assists and conceded rates pool starters and substitutes with one minutes slope.
2. Substitute minutes are drawn from starters' minutes within a bucket: 21.5 predicted, 18.7 actual (v2 19.1 against 18.9).
3. The minutes model given a start overfits (log loss 0.8405; regularised 0.8223, better every season).

## Checks
- Corrupting every result after a deadline changes none of the 97 points-model features (three deadlines).
- The availability model was not in that test. By reading, its inputs use earlier matches only, except next_gap_days,
  which is the club's fixture list; it includes later rescheduling. Dropping it changes log loss by 0.0007 at most (52_avail_nogap.py).
- Availability carried forward 1-7 gameweeks (51_avail_horizon.py, approximate): lower log loss than live at each;
  6/6 seasons up to h = 3, 5/6 at 4, 4/6 at 5-7.
- Balanced starts, live injury flags applied: this script reproduces the live balance exactly.

## FPL Bench rules (53_bench_v2.py)
FPL Bench publishes 2026-27 only, so v2 has **not** been ranked against the other sites. Its rules applied to 167 past
gameweeks (2021-22..2025-26: four development seasons and 2025-26), live injury flags for both:

| mean per gameweek | live | v2 | difference (95% CI) |
|---|---|---|---|
| RMSE | 2.964 | 2.953 | -0.0111 (-0.0157 to -0.0064) |
| MAE | 2.007 | 1.998 | -0.0090 (-0.0131 to -0.0050) |
| NDCG@15 | 0.439 | 0.444 | +0.0046 (-0.0020 to +0.0113) |
| Top-15 accuracy | 0.185 | 0.190 | +0.0048 (-0.0032 to +0.0132) |
| Free Hit points | 67.2 | 67.9 | +0.71 (-1.16 to +2.54) |

## Tried and not adopted
Direct boosting and ridge on points; xG-only team ratings; ownership share instead of the raw count; ownership, price and transfer
trends in the points model; other recency windows; finishing skill; position slopes; position-level recalibration.
Own-fixture pre-match odds would roughly double the given-a-start gain (RMSE 2.9893) but need a live odds feed.

## Before going live
Owner's decision and a dated amendment; refit on all seasons before 2026-27; weekly past-match odds with a pi-ratings
fallback (without market ratings the given-a-start MSE gain is -0.014 instead of -0.028); live versions of the research
inputs; forecast gates unchanged.

## Training windows (after the confirmation, so 2025-26 is development data for this section)
**Minutes and availability (61, 62): keep all seasons.** Training on five-sub seasons only is worse in every fold.
Availability log loss, 2023-24 / 2024-25 / 2025-26: all seasons 0.4289 / 0.4659 / 0.4188; five-sub only 0.4339 / 0.4682 /
0.4193; last season only 0.4363 / 0.4722 / 0.4261. Minutes given a start: v2 (half-life 2 seasons) 0.9021 / 0.9151 /
0.8978; five-sub only 0.9050 / 0.9162 / 0.8984. `five_subs` is already an input to both.
**Defensive contributions (60).** FPL publishes counts for 2016-17..2018-19 and 2025-26 only (2024-25 is filled in below). Live and v2 share one model that pools
them equally. 2025-26 GW9-38 in six blocks, each trained on earlier gameweeks: defenders' hits are 1.096 x predicted when
pooled equally, 1.024 with 2025-26 weighted x20; midfielders 1.026 and 1.075. Best of eleven variants (x20, separate
defender and midfielder/forward fits): log loss 0.3752 against 0.3759 (difference CI -0.0020 to +0.0006), 5 of 6 blocks. Superseded by the sections below.

## Filling the defensive-contribution gap (63, 64)
**2024-25 is recoverable** from the FPL-Core-Insights clone (tackles, blocks, interceptions, clearances, recoveries per
match; 99% of appearances matched). On 2025-26, where FPL's counts exist too, that source gives the same threshold decision
in 99.0% (DEF), 99.3% (MID) and 99.9% (FWD) of appearances.
Tested on all of 2025-26 in eight blocks, starters, actual minutes given, each block trained on earlier gameweeks only:

| | log loss of the hit | blocks better | difference (95% CI) |
|---|---|---|---|
| no 2024-25 (as live) | 0.3749 | | |
| 2024-25 in player history only | 0.3701 | 8/8 | -0.0048 (-0.0078 to -0.0018) |
| and in training, 2016-19 weighted x0.2 | 0.3696 | 8/8 | -0.0053 (-0.0085 to -0.0021) |
| 2024-25 on only, plus opponent effect | 0.3692 | 8/8 | -0.0057 (-0.0090 to -0.0023) |

Nearly all of the gain is player history; the choice of training rows matters little. Most of it falls in GW1-13, when players
had no 2025-26 history yet. The 2026-27 forecast already has 2025-26 history, so expect a smaller gain there.
Defenders' hits stay 7-12% above predicted in these variants. 2025-26 is development data here.

### 2019-20..2023-24 from FBref (65, 66, 67)
Source: `ENG_M_1st_{defense,misc}_player_advanced_match_stats.csv`, JaseZiv/worldfootballR_data GitHub release
`fb_advanced_match_stats`, downloaded 2026-12-22 to data/raw/worldfootballr (git-ignored; no licence stated). SHA-256 starts 412b6ea3
(defense), 0894cfbe (misc). Appearances matched: 98.5-99.7% a season, 2017-18..2023-24; 2021-22 lacks recoveries in about
a fifth of the source rows. Same threshold decision as Core-Insights in 2024-25: DEF 97.9%, MID 99.5%, FWD 100%.

**Definition error in the live training data.** FPL's `tackles` for 2017-18 and 2018-19 averages 0.65 and 0.51 per appearance
against 1.30 and 1.33 in FBref; in 2024-25 and 2025-26 FBref agrees with today's count in 99% of appearances. With today's
definition, defenders' hit rate is 32% and 28%, not 23% and 17%. 2016-17 is before the FBref data and is dropped. Correcting
this does not remove the 2025-26 defender shortfall (still about 10%), so it was not its cause.

Log loss of the hit, starters, actual minutes given:

| | 2020-21..2024-25 | 2025-26 | 2025-26 blocks better than live |
|---|---|---|---|
| live data | (no history: not comparable) | 0.3749 | |
| + 2024-25 only, history half-life 365 d | | 0.3700 | 8/8 |
| + 2024-25 only, half-life 200 d | | 0.3690 | 8/8 |
| all seasons, half-life 365 d | 0.3697 | 0.3705 | 6/8 |
| **all seasons, half-life 200 d** | 0.3691 | 0.3689 | 8/8 |
| all seasons, half-life 200 d, separate DEF and MID/FWD fits | 0.3673 | 0.3696 | 8/8 |

- 2019-24 adds nothing measurable on 2025-26 beyond 2024-25. Its use was choosing the settings on five earlier seasons.
- A 200-day history beats 365 days in 5/5 earlier seasons and 8/8 blocks of 2025-26.
- Separate fits won on the earlier seasons but not on 2025-26. The opponent effect did not help on the earlier seasons.
- Proposed for v2: the bold row (training seasons weighted with a half-life of 1.5 seasons), -0.0060 against live
  (-0.0089 to -0.0031). Choosing it over separate fits used 2025-26. Now in v2 (`Cfg.dc`).
- Inside the full model, 2025-26 starters: points MSE -0.014 (-0.035 to +0.009), RMSE 3.0738 to 3.0715: within noise. Hit log loss
  is lower for all three positions (68_dc_points.py).

## Live build for review (analysis/49_forecast_v2.py)
Runs beside the live forecast and, unless `--live` is given, writes only to data/models_v2 and data/forecasts_v2, which the site
does not read. Review of the GW17 forecast: docs/MODEL_V2_REVIEW.md.
- **Fitted** on every season through 2025-26. 2026-27 enters only as player and team history before the deadline.
- **Checks**: input builders equal the research inputs on 253,509 rows; blanking the results of 2025-26 GW20 changes no input;
  market rates for that deadline agree to 4e-15; v2 without the defcon change still reproduces the confirmed run exactly.
- **Gates**: 26's G1-G8 by the same rules, in v2's own code, plus market rates near pi rates and small distribution shifts.
  26's check of its league yellow-rate helper is not repeated.
- **Later gameweeks**: availability is recalibrated by horizon as live. With both recalibrated walk-forward, v2 has the lower log
  loss in 6/6 seasons at every horizon 1-8 (0.4577 against 0.4748 at 1; 0.6384 against 0.6485 at 8; 69_avail_horizon_recal.py).
  This replaces the 51_avail_horizon.py comparison above, where neither was recalibrated.
- **Fallback**: if match odds are over 21 days behind, the model without market ratings is used (dry run passes all gates).

### Going live
See docs/MODEL_V2_SWITCH.md: the switch is `pipeline/live_model.txt`.
