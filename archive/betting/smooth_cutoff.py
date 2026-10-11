#!/usr/bin/env python3
"""
Replace the arbitrary odds bands with a smooth cutoff function of odds.

THE BANDS HAVE A REAL DEFECT, not just an inelegant one. The 20th-percentile
xG-share cutoff is 0.0615 for the 5-8 band and 0.0377 for 8-12, so a starter
priced 7.99 and one priced 8.01 are judged against cutoffs 63% apart. Every
boundary is a discontinuity the data does not contain, and six independent
per-band estimates also throw away the fact that the underlying relationship
is smooth.

WHAT THE RELATIONSHIP LOOKS LIKE. log(q20) against log(odds) correlates at
-0.92, but it is not a straight line: the cutoff falls steeply to about odds
12 and then flattens onto a floor near 0.032. That floor is a property of
the model rather than the market -- empirical-Bayes shrinkage pulls a
low-usage player's rate toward his position prior, so there is a minimum
share a named starter can be assigned. A functional form has to be able to
bend onto an asymptote.

METHOD. Quantile regression at tau = 0.20 (statsmodels is unavailable, so
pinball loss minimised directly) on a hinge basis in log(odds): the model is
piecewise-linear with knots, which handles the flattening without imposing a
shape. Fitted on DISCOVERY data only and applied unchanged to validation.
"""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize

SPLIT = pd.Timestamp("2024-07-01")
TAU = 0.20
COMMISSION = 0.05
KNOTS = np.log([3.0, 5.0, 8.0, 12.0, 20.0])
rng = np.random.default_rng(17)


def basis(odds):
    """[1, x, (x-k)+ for each knot] with x = log(odds)."""
    x = np.log(np.clip(odds, 1.01, None))
    cols = [np.ones_like(x), x] + [np.clip(x - k, 0, None) for k in KNOTS]
    return np.column_stack(cols)


def fit_quantile(X, y, tau=TAU):
    def pinball(b):
        r = y - X @ b
        return np.mean(np.maximum(tau * r, (tau - 1) * r))
    b0 = np.zeros(X.shape[1])
    b0[0] = np.quantile(y, tau)
    return minimize(pinball, b0, method="Nelder-Mead",
                    options={"maxiter": 20000, "xatol": 1e-9, "fatol": 1e-12}).x


def boot(v, g, n=2000):
    s = pd.Series(v).groupby(g)
    su, cn = s.sum().values, s.count().values
    i = np.arange(len(su))
    o = []
    for _ in range(n):
        k = rng.choice(i, len(i), replace=True)
        c = cn[k].sum()
        o.append(su[k].sum() / c if c else np.nan)
    return np.nanpercentile(o, [2.5, 97.5])


def lay(s):
    return np.where(s.scored == 1, -(s.p_t45 - 1), 1.0 * (1 - COMMISSION))


def main():
    d = pd.read_csv("starters_market_bias.csv")
    d["mdate"] = pd.to_datetime(d.mdate)
    D, V = d[d.mdate < SPLIT].copy(), d[d.mdate >= SPLIT].copy()
    print(f"discovery {len(D):,} rows | validation {len(V):,} rows")

    # fit on the LOG of the share, so the fitted curve cannot go negative
    beta = fit_quantile(basis(D.p_t45.values), np.log(D.xg_share.values))
    D["cut_smooth"] = np.exp(basis(D.p_t45.values) @ beta)
    V["cut_smooth"] = np.exp(basis(V.p_t45.values) @ beta)
    print(f"\nfitted on discovery: below-cutoff share = {(D.xg_share < D.cut_smooth).mean():.3f}"
          f"  (target {TAU})")

    print("\n=== the fitted cutoff function ===")
    print(f"  {'odds':>7}{'smooth cutoff':>16}{'band cutoff':>14}")
    EDGES = [1, 3, 5, 8, 12, 20, 1000]
    bthr = D.assign(bi=pd.cut(D.p_t45, EDGES, labels=False)).groupby(
        "bi").xg_share.quantile(TAU).to_dict()
    for o in [2, 3, 4, 5, 6, 7.99, 8.01, 10, 12, 15, 20, 30, 50]:
        bi = int(pd.cut([o], EDGES, labels=False)[0])
        sm = float(np.exp(basis(np.array([o])) @ beta)[0])
        print(f"  {o:>7.2f}{sm:>16.4f}{bthr[bi]:>14.4f}")
    print("\n  note 7.99 vs 8.01: the band jumps, the function does not.")

    # ---- how many rows does the boundary artifact actually misclassify?
    V["bi"] = pd.cut(V.p_t45, EDGES, labels=False)
    V["cut_band"] = V.bi.map(bthr).astype(float)
    disagree = (V.xg_share < V.cut_band) != (V.xg_share < V.cut_smooth)
    print(f"\n  rows the two rules disagree on: {disagree.sum():,} "
          f"({disagree.mean():.1%} of validation)")

    print()
    print("=" * 74)
    print("VALIDATION -- smooth cutoff vs band cutoff, applied once")
    print("=" * 74)
    print(f"  {'rule':<34}{'n':>7}{'ROI':>9}{'95% CI':>22}{'ROI/liab':>10}")
    for lab, sel in (
            ("BAND, all odds", V[V.xg_share < V.cut_band]),
            ("SMOOTH, all odds", V[V.xg_share < V.cut_smooth]),
            ("BAND, odds 3-12", V[(V.xg_share < V.cut_band) &
                                  (V.p_t45 >= 3) & (V.p_t45 < 12)]),
            ("SMOOTH, odds 3-12", V[(V.xg_share < V.cut_smooth) &
                                    (V.p_t45 >= 3) & (V.p_t45 < 12)])):
        r = lay(sel)
        lo, hi = boot(r, sel.match_id.values)
        print(f"  {lab:<34}{len(sel):>7,}{r.mean():>+9.2%}"
              f"{f'[{lo:+.2%}, {hi:+.2%}]':>22}"
              f"{r.sum()/(sel.p_t45-1).sum():>+10.2%}")

    print()
    print("  by validation season (smooth, all odds):")
    V["season"] = np.where(V.mdate.dt.month >= 8, V.mdate.dt.year,
                           V.mdate.dt.year - 1)
    sm = V[V.xg_share < V.cut_smooth]
    for s, g in sm.groupby("season"):
        r = lay(g)
        print(f"    {s}  n={len(g):>5,}  ROI {r.mean():>+8.2%}  "
              f"strike {g.scored.mean():.4f} vs implied {(1/g.p_t45).mean():.4f}")

    # ---- does a tighter tau do better? fitted on discovery, checked once
    print()
    print("  sensitivity to the quantile chosen (fit on discovery each time):")
    for tau in (0.10, 0.15, 0.20, 0.30):
        b = fit_quantile(basis(D.p_t45.values), np.log(D.xg_share.values), tau)
        c = np.exp(basis(V.p_t45.values) @ b)
        s = V[V.xg_share < c]
        r = lay(s)
        lo, hi = boot(r, s.match_id.values)
        print(f"    tau={tau:.2f}  n={len(s):>5,}  ROI {r.mean():>+8.2%}  "
              f"[{lo:+.2%}, {hi:+.2%}]")

    json.dump({"note": "cutoff = exp(basis(odds) @ beta); "
                       "basis = [1, log(odds), hinge at each knot]",
               "knots_log_odds": KNOTS.tolist(),
               "knots_odds": np.exp(KNOTS).tolist(),
               "beta": beta.tolist(), "tau": TAU},
              open("lay_rule_smooth.json", "w"), indent=1)
    print("\nsaved -> lay_rule_smooth.json")


if __name__ == "__main__":
    main()
