# Model v4 research: frozen design and confirmation rule

Written 2026-12-25 (local time), after development on 2021-22..2024-25 and **before any of these variants was scored on 2025-26**. 2026-27 is not used.
2025-26 has been scored by v1, v2 and v3 variants, so it is a check, not an untouched season. No choice below used it.

## Frozen design (changes to v3; the points model is v3's)
1. **Late forecast.** Flags, transfers and ownership from the last archived FPL snapshot at least 90 minutes before the deadline (about 4 to 5 hours before).
2. **Injury history.** Start rates counted only over matches the player was fit for; whether recent absences were flagged; type of injury.
3. **Crowd.** FPL transfers in the window and in its last day, relative to ownership.
4. **Squad network B** (analysis/research/100): trained on all leagues' line-ups before the season, told who is ruled out; its start and
   substitute probabilities are inputs to the availability model.
5. **Balance.** One goalkeeper and ten outfield starts per team. Training seasons weighted with a half-life of 3 seasons.
Variant name: `rec_netB` in analysis/research/99_avail_lab2.py.

## Confirmation on 2025-26 (one run, no changes afterwards)
Players owned by 1% or more, gameweek totals, against v3 as built (flags 24 h before the deadline).
Passes if MSE is lower, the 95% gameweek-bootstrap interval excludes zero, and availability log loss is lower.
Reported without a pass mark: v3 with late flags only; the design without the network.

## Frozen files (SHA-256, first 16 characters)
- 09c29501d982e18d analysis/research/92_flag_features.py
- a436a0310aa47706 analysis/research/93_design.py
- 671c6b41cb469025 analysis/research/94_avail_lab.py
- cf06e462b59028ea analysis/research/95_squad_data.py
- 029b206870f9034f analysis/research/99_avail_lab2.py
- 4d9c63d50b50fccf analysis/research/100_squad_net2.py
- cebf6465c7e8c881 analysis/research/97_points_eval.py
