# Prototype: calendar-time uncertainty scaling (season-transition problem)

Extends v1 with a Glicko-style rating-uncertainty scalar per team (see
`uncertainty_pi_rating_model.py`): uncertainty grows with elapsed calendar
days since a team's last match (`sigma2 += q_day * days_elapsed`, the
Glicko RD-growth idea and the WHR Wiener-process idea), and each match
played shrinks it back down via a Bayesian precision update
(`1/sigma2_new = 1/sigma2_grown + m_info`, the simplified 1D
Kalman-filter/state-space idea from Rue & Salvesen / Koopman & Lit). The
resulting `sigma2_grown / sigma2_ref` ratio scales that team's
`lr_attack`/`lr_defence` for its next update — no hand-picked "grace
period," no explicit season-boundary flag, just the real day-gap.

## What I fit

Held all v1 hyperparameters fixed at their fitted values and fit only the
three new ones (`q_day`, `m_info`, `sigma2_init`) against the same
walk-forward Poisson NLL objective. Output: `fitted_params_v1_uncertainty.json`.

## Result — the mechanism works directionally, but the fit is net worse as configured

Fitted multipliers by gap length since a team's last match:

| gap since last match | matches | mean learning-rate multiplier | NLL vs v1 (this bucket) |
|---|---|---|---|
| ≤10 days (normal week) | 20,094 | **0.57×** | +108.5 (worse) |
| 11-20 days | 3,279 | 0.77× | +22.7 (worse) |
| 21-30 days | 272 | 0.97× | +2.4 (worse) |
| 31-45 days | 39 | 1.47× | -0.2 (better) |
| 46-60 days | 101 | 1.83× | -0.3 (better) |
| 60+ days (close season) | 674 | **2.86×** | **-1.5 (better)** |

Overall NLL: v1 = 71,301.0, uncertainty-scaled = 71,430.1 (worse by 129.1).

**The directional signal is exactly right**: the multiplier rises smoothly
from 0.57× in a normal in-season week to 2.86× after a genuine close
season, a ~5x relative swing, entirely from the real calendar gap with no
season flag — and it does improve the fit specifically in the long-gap
buckets, which is the problem we set out to fix.

**But it's a net loss overall**, and I can point to why rather than just
report the number: the reference point I normalized the multiplier against
(`sigma2_ref = 1/m_info`, meant to represent "no elapsed-time growth")
isn't actually the true steady-state uncertainty under *repeated* ~7-day
gaps — the real fixed point of grow-then-shrink under a 7-day cadence sits
below that reference, so the fitted multiplier for normal weekly play
comes out at 0.57× rather than the intended ~1×. Since `lr_attack` /
`lr_defence` were left fixed at the values v1 tuned *assuming* a constant
1× multiplier, ~82% of matches (the ≤10-day bucket) are now being updated
at roughly half the learning rate they were tuned for, which swamps the
genuine improvement on the ~3% of matches with a real gap.

## What this means, and what fixing it would take

This isn't a dead end — it's a calibration bug in the prototype, not a
flaw in the underlying idea (Glicko / WHR-style uncertainty scaling is
well-precedented, as discussed). Two ways to fix it:

1. **Correct normalization**: derive the true fixed point of the
   grow-then-shrink recursion under a representative ~7-day gap and
   normalize the multiplier against *that* instead of the zero-growth
   asymptote, so normal weeks land at ~1× by construction.
2. **Joint refit**: refit `lr_attack`/`lr_defence` together with
   `q_day`/`m_info`/`sigma2_init` rather than holding them at v1's values,
   so the base learning rates absorb whatever the "normal week" multiplier
   actually settles at.

Either is a small, cheap change (same 3-6 dimensional optimization,
~10 minutes), not a redesign.

## v2 — joint refit of lr_attack/lr_defence with the uncertainty params

Took the second option: refit `lr_attack` and `lr_defence` jointly with
`q_day`/`m_info`/`sigma2_init` instead of holding them at v1's values
(`fit_uncertainty_v2.py` → `fitted_params_v1_uncertainty_v2.json`).

Result: NLL = 71,285.0, a small improvement over v1's 71,301.0 (-16.0,
about 0.02%) — so on paper it now edges out v1 overall, including on
normal-week matches this time. But look closer and there's a real problem:

- `lr_attack` and `lr_defence` were both pushed to **0.496 and 0.490** —
  right against the upper bound I'd set (0.5) on the search. That's the
  optimizer telling you the boundary is binding, not that it found an
  interior optimum.
- The gap-bucket multiplier ratio (close-season vs normal-week) collapsed
  from the dramatic ~5x swing in the first (mis-normalized) attempt to a
  much flatter **1.76x** (0.185 vs 0.105) — a far more modest effect than
  what motivated this whole exercise.

**Why**: `lr_attack` and the uncertainty multiplier only ever appear in the
model multiplied together (`lr_attack * mult`). That means their overall
*scale* is not separately identifiable from in-sample likelihood alone —
the optimizer can trade off "big base learning rate, small average
multiplier" against "small base learning rate, big average multiplier" and
land on similar NLL. It settled on the former, pinned against my bound,
which produced the flatter multiplier ratio above. The tiny net NLL
improvement (-16 out of 71,301, on 24,614 matches) is well within the kind
of noise this kind of in-sample joint optimization can produce — I would
not call this a validated win.

**The deeper issue this points to**: total in-sample NLL is dominated by
the 82% of matches with a normal ≤10-day gap, so it's a poor lens for
judging a feature that's specifically meant to matter on the ~3% of
matches with a real gap. A cleaner test would score *only* the long-gap
matches (or their downstream few weeks) out-of-sample, rather than
optimizing one pooled likelihood across all of them — which is really a
Stage 4 (proper backtest) job, not something an in-sample hyperparameter
fit can settle on its own.

## Where this leaves things

The idea (Glicko/WHR-style calendar-time uncertainty) is well-precedented
and the mechanism is implemented correctly — but two attempts at fitting it
purely against in-sample walk-forward likelihood both ran into the same
wall: the overall NLL is the wrong signal to tune or judge this feature by,
because it's dominated by matches the feature isn't meant to change much.
I'd rather say that plainly than keep polishing an in-sample number that
isn't measuring the right thing.

**Recommendation**: park further tuning of this specific mechanism until
Stage 4, where it can be judged properly — e.g. compare v1 vs the
uncertainty-scaled model on RPS/log-loss restricted to matches within the
first N games of a season (or first game after any 30+ day gap),
out-of-sample. That's a direct, honest test of "does this help the exact
problem it's meant to help," instead of an aggregate number that a base
learning rate can quietly dominate.
