"""Two-stage check: choose features on test seasons 2018-2021, then evaluate the
chosen set untouched on 2022-2025.  Also a 20-shuffle null for the whole pipeline."""
import numpy as np, pandas as pd, sys
from draw_fd_model import *  # data prep + helpers (main block not executed)
rng = np.random.default_rng(99)
cands = ["sup", "abs_sup", "tot", "sup_x_tot", "tot2", "rest_min", "rest_diff", "short_both", "prog", "prog2",
         "midweek", "hour", "prop_sum", "prop_h", "prop_a", "drift", "book_gap"]
def wf(cols, y, seasons_test):
    p = np.full(len(y), np.nan)
    for s in seasons_test:
        te, tr = seasons == s, seasons < s
        Xa = X[cols].values
        p[te] = fit_logit_offset(Xa[tr], y[tr], off[tr])(Xa[te], off[te])
    return p
mk = 1 / (1 + np.exp(-off))
sel_seasons, hold_seasons = [2018, 2019, 2020, 2021], [2022, 2023, 2024, 2025]
msel = np.isin(seasons, sel_seasons); mhold = np.isin(seasons, hold_seasons)
gain = {}
for f in cands:
    p = wf(["slope", f], y0, sel_seasons)
    gain[f] = (ll(p[msel], y0[msel]) - ll(mk[msel], y0[msel])).mean()
chosen = [f for f, g in sorted(gain.items(), key=lambda x: x[1]) if g < 0]
print("selection-period gains (2018-2021):", {k: round(v, 5) for k, v in sorted(gain.items(), key=lambda x: x[1])})
print("chosen:", chosen)
for name, cols in (("A only", ["slope"]), ("A + chosen", ["slope"] + chosen)):
    p = wf(cols, y0, hold_seasons)
    d = ll(p[mhold], y0[mhold]) - ll(mk[mhold], y0[mhold])
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
    print(f"holdout 2022-2025 n={mhold.sum()}  {name:11s} {d.mean():+.5f}  [{np.percentile(bs,2.5):+.5f}, {np.percentile(bs,97.5):+.5f}]  better in {(bs<0).mean():.0%}")
# null for the same two-stage procedure
dec = pd.qcut(off, 10, labels=False)
nv = []
for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 20):
    ys = y0.copy()
    for d_ in range(10):
        idx = np.where(dec == d_)[0]; ys[idx] = rng.permutation(y0[idx])
    g = {}
    for f in cands:
        p = wf(["slope", f], ys, sel_seasons); g[f] = (ll(p[msel], ys[msel]) - ll(mk[msel], ys[msel])).mean()
    ch = [f for f, v in g.items() if v < 0]
    p = wf(["slope"] + ch, ys, hold_seasons)
    nv.append((ll(p[mhold], ys[mhold]) - ll(mk[mhold], ys[mhold])).mean())
print(f"null of the two-stage procedure: mean {np.mean(nv):+.5f}, 5th pct {np.percentile(nv,5):+.5f}, min {np.min(nv):+.5f}")
