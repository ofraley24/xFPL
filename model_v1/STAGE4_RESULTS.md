# Stage 4 v1 — out-of-sample evaluation

Single train/test split (a full multi-origin rolling backtest is a natural
follow-up, not yet built): **train** = all matches before **2024-08-01**
(20,501 matches), **test** = everything from 2024-08-01 onward (4,113
matches, ~2 seasons). All hyperparameters below were fit using **only**
train-period matches; ratings then continue to evolve match-by-match
through the test period using real outcomes as they occur (as a live
deployment would), predicting each test match from state built only from
matches strictly before it. Scored on RPS (Epstein 1969 / Constantinou &
Fenton 2012) and log-loss on the 1X2 outcome, computed from each model's
Dixon-Coles score matrix, over the 3,750 test matches common to all three
models below (the DC-MLE benchmark's first quarterly refit point trims
~2 months off the front of the test window).

## Headline result: v1 beats the literature's benchmark, out-of-sample

| model | RPS | log-loss |
|---|---|---|
| **v1 pi-rating** (alpha=0.47, the fitted blend) | **0.1997** | **0.9837** |
| pi-rating, alpha pinned to 0.8 | 0.1995 | 0.9832 |
| Weighted-MLE Dixon-Coles benchmark | 0.2014 | 0.9885 |

This is Stage 1's explicit bar: *"benchmark against a weighted-MLE
Dixon-Coles model your dual-Elo must match or beat on out-of-sample RPS."*
It does — both pi-rating variants beat the MLE Dixon-Coles benchmark
out-of-sample, which justifies the extra complexity of the online rating
system over a periodically-refit static MLE fit. For external context, the
literature review cites CatBoost-on-pi-ratings at RPS≈0.1925 (state of the
art among published approaches) and rating-only benchmarks (Berrar,
Constantinou's hybrid) around 0.208–0.210 — v1's 0.1997 sits closer to the
strong end of that range than the weak end, though this isn't a
head-to-head comparison (different data, different years).

## The alpha question, finally answered properly

This is the direct payoff of building a proper out-of-sample harness. In
the earlier in-sample walk-forward fit, alpha=0.47 clearly beat alpha=0.8
(NLL 71,301 vs 71,426) — and I showed that gap was real, not a fitting
artifact. **Out-of-sample, the result reverses**: alpha=0.8 is marginally
*better* than the fitted 0.47 (RPS 0.1995 vs 0.1997, log-loss 0.9832 vs
0.9837). The margin is small — not a decisive win for 0.8 either — but the
direction matches exactly the mechanism I flagged earlier: fitting alpha
against in-sample one-step-ahead goal likelihood mechanically rewards
tracking the noisy goal signal, while true predictive skill (what
out-of-sample RPS measures) rewards the smoother, less noisy xG signal
more than the in-sample fit gave it credit for. This is consistent with
your previous model's 80/20 split being closer to right than v1's
data-fit 0.47 — worth reweighting v1 toward a higher alpha (a value
around 0.7-0.8 looks like a better default than 0.47 pending a fuller
rolling-origin confirmation).

## The uncertainty-scaling question — still not resolved, and I want to be upfront about why

I evaluated the calendar-time uncertainty model (`fitted_params_v1_uncertainty_v2.json`)
on the same test matches, broken out by the gap since each team's last
match:

| gap bucket | matches | RPS: v1 | RPS: uncertainty model | delta |
|---|---|---|---|---|
| ≤10 days | 3,332 | 0.2005 | 0.2004 | -0.0002 |
| 11-20 days | 550 | 0.1871 | 0.1868 | -0.0003 |
| 21-30 days | 53 | 0.2117 | 0.2065 | -0.0052 |
| 46-60 days | 6 | 0.1428 | 0.1489 | +0.0061 |
| 60+ days (close season) | 139 | 0.1842 | 0.1828 | -0.0014 |

Overall RPS: v1 = 0.1984, uncertainty model = 0.1980 (a negligible -0.0003
improvement on this common-match subset). **Important caveat**: unlike
every other number in this document, the uncertainty model's
hyperparameters here were fit on the *full* dataset (including the test
period) — I reused the earlier joint-refit result rather than re-running
another ~13-minute train-only fit, so this specific comparison has a small
amount of leakage in the uncertainty model's favour. Even so, the effect
size is small, and the buckets that matter most (the 30+ day gaps) have
very few matches in this single two-season test window — 139 close-season
matches and only 6 in the 46-60 day bucket, nowhere near enough to
distinguish a real effect from noise. **Honest verdict: still open.** The
mechanism is directionally plausible and not obviously wrong, but this
data slice can't confirm or rule it out. Answering it properly needs
either a multi-origin rolling backtest (so every season transition in the
10+ years of history contributes test observations, not just one) or a
clean train-only refit — both of which are natural next steps if you want
to keep pursuing this specific idea, but given how small and noisy the
signal is even where measured, I'd weight it below the alpha finding and
below Stage 3 features in priority.

## What Stage 4 still needs

- **Multi-origin rolling backtest**, not just one train/test split — the
  single 2024-08-01 cutoff is a reasonable v1 but the literature review
  asks for rolling-origin, and it would also fix the uncertainty-model
  sample-size problem above.
- **Vig-removed closing odds benchmark** — no bookmaker odds are in the
  Understat data, so the "beat the closing line" half of Stage 4 is
  entirely unbuilt. Needs a separate data source.
- The Dixon-Coles MLE benchmark's trailing window (3 years) and quarterly
  refit cadence are practical simplifications of the literature's
  continuous-history exponential decay — reasonable for a benchmark, not
  claimed as the strongest possible MLE competitor.
