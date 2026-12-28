# Outside data: frozen design and confirmation rule

Written 2026-12-24, after development on 2021-22..2024-25 and **before any of these variants was scored on 2025-26**.
2026-27 is not used anywhere. 2025-26 has already been scored by v1 and v2 (docs/MODEL_V2.md) and was used to choose v2's defcon part,
so it is a useful check but not an untouched season. No choice below used it.

## Frozen design (changes to v2)
1. **Squad data.** Availability model gets features from line-ups in all competitions (Transfermarkt-derived CC0 dataset): starts and minutes in cup and European
   matches, record at earlier clubs, depth chart at the player's detailed position, market value, age, matches since a manager change.
   *A* = appearances only (available live now). *B* = also the bench lists (needs a new live source).
2. **Learned flags.** FPL injury flags 24 h before the deadline are model inputs; ruled-out players are still zeroed and the team rebalanced.
3. **Match odds.** The fixture's own pre-match odds replace v2's market-lagged team rates.
Scripts: analysis/research/71-77. Learner, folds and settings are v2's, unchanged.

## Confirmation on 2025-26 (one run, no changes afterwards)
Compared with v2 with live-style flags, players owned by 1% or more, summed over the gameweek. Reported whatever the result.
- **A + odds** passes if MSE is lower and the 95% gameweek-bootstrap interval excludes zero, and availability log loss is lower.
- **B + odds** passes by the same rule. B replaces A only if its MSE is also lower than A's.
- Each part alone (squad data, learned flags, odds) is reported, with no pass mark.

## Frozen files (SHA-256, first 16 characters)
- e16134e63b2c91e6 *analysis/research/73_tm_features.py
- 567d612ca34e4922 *analysis/research/75_avail_flags.py
- aa32c53c8a2f4116 *analysis/research/77_points.py
- f9e46ecf318efebc *analysis/research/44_full_v2.py
