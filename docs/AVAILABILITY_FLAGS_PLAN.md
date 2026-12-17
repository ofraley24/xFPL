# Flags and transfers in the availability model: pre-registered plan

Written 2026-12-17, before any run of the models below. It replaces the untested flags heuristic (D in
docs/AVAILABILITY_PLAN.md, `apply_flags` in 26_forecast.py) with a fitted adjustment. The adjustment also uses
FPL transfers, and serves forecast runs 48 h and 24 h before the deadline.

**Already seen (exploratory, 2026-12-17, not part of this test).**
- With the full deadline window of FPL transfers added as linear features to the availability model, log loss
  fell 5.8% in development (−7.0% for regular starters). With the previous window's transfers it fell 0.8%.
- Scored on 2026-27 with snapshot features, about 61% of the gain survived 24 h before the deadline and about
  43% at 48 h.
- Model P(start) before flags is far too high for flagged regulars (0% flag: 0.50 predicted, 0 starts).
- These results motivated the plan. Neither the feature set below nor its evaluation has been run.

## 0. Data

- `data/interim/hist_flags_transfers.parquet`: FPL's player list (status, chance of playing, news,
  `news_added`, `transfers_in_event` / `transfers_out_event`, ownership, price), about 24 h and 48 h before
  each deadline.
- Sources: Wayback Machine captures of `bootstrap-static` (2019-20 onward), and the FPL-Core-Insights git
  history (from 2024-12-30).
- Rows marked `best` (the snapshot closest to the target time) are used.
- Coverage: 2020-21 onward, 24-38 gameweeks a season per target. 2019-20 (≤ 5 gameweeks) is not used.
- Sources agree within 3 h: status and chance of playing are equal on 99.8% of rows, and transfers correlate
  at 0.999.
- Checks already applied: snapshot taken at least 1 h before the deadline; the snapshot's next gameweek equals
  the round.
- The build scripts move from the scratchpad into the repository (`pipeline/13_build_hist_flags.py`) before
  the run, so the table can be rebuilt. Raw captures stay in `data/raw/wayback_bootstrap/`.

## A. Design: a second stage on top of the existing model

The availability model of AVAILABILITY_PLAN.md A is kept as it is, fitted on 2016-17 onward. A second stage
adjusts its next-gameweek output for a snapshot. Snapshots exist only from 2020-21, and this way the first
stage keeps its full history.

- Rows: player-fixtures of the deadline's own gameweek (double gameweeks: both fixtures), one copy per
  available target (24 h, 48 h), for players in the snapshot. Classes as before: start, sub, none.
- First-stage input: the walk-forward out-of-sample predictions in `availability_predictions.parquet` (the
  fold model of each season), entered as log(P(start)/P(none)) and log(P(sub)/P(none)).
- Second-stage model: multinomial logistic regression, standardised inputs, L2 penalty C = 1.

**Flag features (variant B):**
- status one-hot: d, i, s, n, u; a is the reference;
- chance of playing next round, one-hot: 0, 25, 50, 75; blank or 100 is the reference;
- return date: an indicator that the news gives a return date after the fixture's kickoff (the
  `RETURN` pattern of 26_forecast.py);
- news age: log1p of days since `news_added`, for flagged players only (0 otherwise).

**Transfer features (variant C, in addition to B):**
- owners at the snapshot = ownership % × total managers / 100. Total managers come from the snapshot, else
  from the nearest snapshot of the same season.
- sell share = transfers out / (owners + 1000);
- buy share = transfers in / (owners + 1000);
- net share = (in − out) / all transfers in so far that window × 100, signed log;
- log hours to the deadline, and its product with the sell share and the net share.

All of these are shares, so they mean the same at 24 h and 48 h. Counts are not used.

## B. Walk-forward

- The second stage for test season s is fitted on snapshot rows of 2020-21..(s − 1) only, on first-stage
  predictions that are themselves out-of-sample.
- Development test seasons: 2021-22..2025-26.
- Reported only: 2026-27. Live rows are scored with the live first-stage model.

## C. Variants compared (same rows, same snapshots)

| Variant | Content |
|---|---|
| A0 | First stage only, no flags. |
| A | First stage + `apply_flags` with the snapshot's flags (what runs live today). |
| B | First stage + second stage with flag features. |
| C | B + transfer features. |

Every variant then goes through the team balance step (2026-12-13 amendment: P(start) sums to 11 and P(sub)
to the five-substitute target per team-match), as live. Metrics are computed after balance; before-balance
results are reported too.

## D. Rule

**B is adopted if all of the following hold:**
1. Multiclass log loss is below A's in every development season, separately at 24 h and at 48 h.
2. On pooled development rows, for P(start) and for P(sub), the mean prediction is within 0.01 of the
   observed rate, and the calibration slope is within [0.9, 1.1].
3. On pooled development rows of flagged players (status not a, or chance < 100), log loss is not above A's.

**C replaces B** if C also passes 1-3, and its log loss is below B's in every development season at both
targets. Otherwise the more complex variant is rejected and the simpler one that passes is kept. If neither B
nor C passes, `apply_flags` stays.

## E. Report only

- Results by target (24 h, 48 h) and by hours to the deadline in bins.
- By group: regular starters (7+ of the last 10), fringe players, each status, each chance level, sell-share
  bins.
- Reliability of P(start) and P(sub) by decile.
- 2026-27 scored as in B.
- The first measurement of `apply_flags` against A0, with a test it never had.

Output: `analysis/41_availability_flags.py` and `docs/AVAILABILITY_FLAGS_RESULTS.md`.

## F. Use, if adopted (each step separately, after the result)

- The adjustment runs in the late forecast runs, at 48 h and 24 h before the deadline, on the run's own
  snapshot. The forecast run right after a gameweek ends keeps `apply_flags`: there are no snapshots from that
  long before a deadline, so the adjustment is untested there. A later extension could fetch Wayback captures
  about 96 h before each deadline.
- Later gameweeks (horizon h ≥ 2) are unchanged. The return-date rule of `apply_flags` still zeroes fixtures
  before a stated return.
- A dated amendment in PROTOCOL_AMENDMENTS.md before any live use, with a new model file carrying
  `train_fingerprint`.
- Separate decisions, not settled here:
  - Which forecast the track record scores, and the late-run schedule in `auto_refresh.py` and the cloud
    collector.
  - European and cup fixtures in the schedule: a separate plan, since there is no fixture history before
    2024-25 locally.
