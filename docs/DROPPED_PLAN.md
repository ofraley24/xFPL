# Injured or dropped: flag history in the availability model, pre-registered plan

Written 2026-12-17, before any run. Future work ("Why a player missed matches") notes that the availability model
sees only minutes and starts: a player who missed matches injured and one who lost his place look alike. A strong
season-long record then keeps P(start) high for the second. Example: on 2026-12-12, Semenyo had P(start) 0.69 with
1 start in GW11-14 and FPL status available; 8 players had P(start) > 0.6 with at most one start in the last four.
This plan tests whether FPL's flags during those missed matches tell the two apart.

**Already seen.** Only the examples above. No feature below has been computed or run.

**Why it matters.** Scored like FPL Bench (docs/BENCH_FLAGS.md), knowing who plays would cut the squared error
on owned players by 15%. Biases in points given a start account for 0.3%, so availability is the lever left.

## 0. Data

- Flag per player and past gameweek g: FPL status and chance of playing in the snapshot before g's deadline,
  from `data/interim/hist_flags_transfers.parquet` (pipeline/13_build_hist_flags.py). The 24 h snapshot is
  used, else the 48 h one; the gameweek counts as unknown if it has neither. Coverage is from 2020-21.
- Flagged = status d, i, s or n, or chance of playing below 100.
- A fixture in gameweek g is counted as flagged if the player was flagged at g's deadline or at g+1's.
  g+1's counts only if g+1 is before the current round, so this reads only deadlines that have passed. It
  catches players injured after g's deadline, who are flagged only from the next one.
- Status u (left the club) is not a flag here. Those rows are dropped by the first stage's universe anyway.

## A. Features (computed at the current deadline from earlier fixtures only)

Over the player's last 4 fixtures (rows of master.parquet, kickoff order, strictly before the current
gameweek):
- `fit_nostart4`: fixtures he did not start while not flagged, i.e. available and left out;
- `flag_nostart4`: fixtures he did not start while flagged;
- `unk_nostart4`: fixtures he did not start with the flag unknown;
- `streak_flag_share`: in his current run of consecutive zero-minute fixtures, the share flagged, with
  unknown fixtures left out. 0 with no streak; an indicator when the streak has only unknown fixtures;
- `regular_x_fit`: `fit_nostart4` × (starts in the last 10 / 10), aimed at established starters who lost
  their place.

These go into a second stage on the first-stage availability model. The method is the same as
docs/AVAILABILITY_FLAGS_PLAN.md A: multinomial logistic regression, standardised inputs, L2 C = 1. The inputs
are the first stage's out-of-sample log-odds log(P(start)/P(none)) and log(P(sub)/P(none)), plus:

| Variant | Inputs | Serves |
|---|---|---|
| H | the features above | the early run, right after a gameweek ends; uses no deadline snapshot |
| CH | variant C's features (flags and transfers at the deadline) + the features above | the 48 h and 24 h runs |

## B. Rows and walk-forward

- **H:** every player-fixture of a gameweek in `availability_predictions.parquet` (fold models; 2026-27
  from the live model, as in 41), 2020-21 onward. The current deadline's snapshot isn't needed, only
  earlier ones.
- **CH:** the rows of 41 (gameweeks with a 24 h / 48 h snapshot, players in it).
- Fitting: the second stage for test season s is fitted on 2020-21..s-1. Development seasons are
  2021-22..2025-26; 2026-27 is reported only.
- All variants are team-balanced as live (26_forecast.balance, with the substitution-regime targets of 41).

## C. Comparisons

- **Early run:** H against A0, the first stage alone.
  - The live early run applies `apply_flags` with flags from about 4 days before the deadline. There are
    no historical snapshots from then, so that cannot be reconstructed.
  - Both H and A0 here lack the current deadline's flags, so the test isolates the flag-history information.
- **Late runs:** CH against C, at 24 h and 48 h separately.

## D. Rule

**H is adopted for the early run if:**
1. Log loss after balance is below A0's in every development season.
2. On pooled development rows, P(start) and P(sub) are calibrated as in the flags plan: mean within 0.01 of
   observed, slope in [0.9, 1.1].
3. On the target group, pooled development log loss is below A0's. The target group is players with at least
   7 starts in the last 10 and at least one non-start in the last 4.

**CH replaces C if:**
1. Log loss after balance is below C's in every development season at both 24 h and 48 h.
2. It is calibrated as above.
3. On the target group, it is not worse than C.

## E. Report only

- P(start), observed against predicted, by `fit_nostart4` (0 / 1 / 2 / 3-4) and for the target group.
- FPL Bench-style scoring on owned players (as 42_bench_flags.py): RMSE and MAE, and the Free Hit
  leaderboard for CH against C at 24 h.
- Coverage: the share of rows with any unknown fixture in the last 4.
- 2026-27, including GW15, where the Semenyo example comes from.

Output: `analysis/44_injured_vs_dropped.py` and `docs/DROPPED_RESULTS.md`.

## F. Use, if adopted (separate steps, each after the result)

- Live, the flag history comes from our own snapshots (`data/raw/fpl_api`, from 2026-10-11) and the cloud
  collector's. Earlier gameweeks of 2026-27 come from the historical table. A step building the per-gameweek
  flag history from those sources is needed.
- A dated amendment in PROTOCOL_AMENDMENTS.md with a new model file carrying `train_fingerprint`. H would
  replace the first stage's output in the early run, before `apply_flags`. The order of H and `apply_flags`
  is a decision for the amendment.
- CH depends on variant C going live first, which is itself not decided.
