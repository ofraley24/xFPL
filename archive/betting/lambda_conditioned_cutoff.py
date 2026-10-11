#!/usr/bin/env python3
"""
Should the cutoff depend on team lambda as well as odds?

THE THEORETICAL POINT IS CORRECT. A player's open-play goal expectation is
lambda_op * share, so P(scores) ~ 1 - exp(-lambda_op * share * mins/90).
Two players with the same share but different team lambdas do not have the
same scoring probability, and a threshold on share alone ignores that.

BUT CONDITIONING ON ODDS ALREADY PARTLY CONDITIONS ON LAMBDA, because the
price reflects lambda * share. So "low share at these odds" can mean two
different things:

  (a) the MODEL thinks this player's goal expectation is below what the
      price implies -- a genuine model-market disagreement; or
  (b) the player is simply on a high-scoring team, so the same price is
      reached with a smaller slice of a bigger pie.

Thresholding on share conflates them. Thresholding on lambda_op * share
isolates (a): conditional on odds, the market's implied goal expectation is
roughly fixed, so the model's lambda_op * share IS the disagreement.

FOUR CUTOFF VARIABLES ARE COMPARED, each fitted as a smooth conditional
quantile on discovery and applied once to validation:

  1. xg_share | odds                  the current rule
  2. lambda_op * share | odds         the theoretically right quantity
  3. p_new | odds                     the full model probability
  4. xg_share | (odds, lambda)        a 2-D surface, share cut varying with
                                      team strength

If (2) beats (1), the rule should be restated in goal-expectation terms. If
(1) beats (2), then the lambda_team component is carrying signal in its own
right, which would itself be worth understanding.
"""
import numpy as np
import pandas as pd
from scipy.optimize import minimize

SPLIT = pd.Timestamp("2024-07-01")
TAU = 0.20
COMMISSION = 0.05
KNOTS = np.log([3.0, 5.0, 8.0, 12.0, 20.0])
rng = np.random.default_rng(23)


def basis1(odds):
    x = np.log(np.clip(odds, 1.01, None))
    return np.column_stack([np.ones_like(x), x] +
                           [np.clip(x - k, 0, None) for k in KNOTS])


def basis2(odds, lam):
    """odds basis plus team-lambda terms and an interaction."""
    B = basis1(odds)
    l = np.log(np.clip(lam, 0.2, 5.0))
    return np.column_stack([B, l, l * np.log(np.clip(odds, 1.01, None)), l ** 2])


def fit_quantile(X, y, tau=TAU):
    def pinball(b):
        r = y - X @ b
        return np.mean(np.maximum(tau * r, (tau - 1) * r))
    b0 = np.zeros(X.shape[1]); b0[0] = np.quantile(y, tau)
    return minimize(pinball, b0, method="Nelder-Mead",
                    options={"maxiter": 40000, "xatol": 1e-9,
                             "fatol": 1e-12}).x


def boot(v, g, n=2000):
    s = pd.Series(v).groupby(g)
    su, cn = s.sum().values, s.count().values
    i = np.arange(len(su)); o = []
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
    d["season"] = np.where(d.mdate.dt.month >= 8, d.mdate.dt.year,
                           d.mdate.dt.year - 1)
    d["lam_share"] = d.lam_op * d.xg_share          # player open-play goals
    D, V = d[d.mdate < SPLIT].copy(), d[d.mdate >= SPLIT].copy()
    print(f"discovery {len(D):,} | validation {len(V):,}")

    # ---- how much does lambda actually vary once odds are fixed?
    print()
    print("=" * 76)
    print("0.  DOES LAMBDA VARY AT ALL ONCE ODDS ARE FIXED?")
    print("=" * 76)
    print("  if it did not, conditioning on odds would already handle it")
    D["ob"] = pd.qcut(D.p_t45, 6, duplicates="drop")
    t = D.groupby("ob", observed=True).agg(
        n=("lam_team", "size"), lam_p10=("lam_team", lambda s: s.quantile(.1)),
        lam_med=("lam_team", "median"),
        lam_p90=("lam_team", lambda s: s.quantile(.9)),
        share_med=("xg_share", "median"),
        lamshare_cv=("lam_share", lambda s: s.std() / s.mean()),
        share_cv=("xg_share", lambda s: s.std() / s.mean()))
    print(t.round(3).to_string())
    print()
    print("  lambda spans roughly a factor of two inside every odds band, so")
    print("  there is real variation for a lambda term to use. Note also the")
    print("  two CV columns: if lambda*share were pinned down by the price it")
    print("  would have the SMALLER spread.")

    VARIANTS = [
        ("1. share | odds  (current rule)", "xg_share", False),
        ("2. lambda_op x share | odds", "lam_share", False),
        ("3. model p | odds", "p_new", False),
        ("4. share | (odds, lambda)", "xg_share", True),
    ]

    print()
    print("=" * 76)
    print("VALIDATION -- each cutoff fitted on discovery, applied once")
    print("=" * 76)
    results = {}
    for lab, col, use_lam in VARIANTS:
        Xd = basis2(D.p_t45.values, D.lam_team.values) if use_lam \
            else basis1(D.p_t45.values)
        Xv = basis2(V.p_t45.values, V.lam_team.values) if use_lam \
            else basis1(V.p_t45.values)
        beta = fit_quantile(Xd, np.log(np.clip(D[col].values, 1e-9, None)))
        cd = np.exp(Xd @ beta)
        cv = np.exp(Xv @ beta)
        hit_d = (D[col].values < cd).mean()
        Vv = V.copy()
        Vv["sel"] = V[col].values < cv
        results[lab] = Vv
        for window, mask in (("all odds", np.ones(len(Vv), bool)),
                             ("odds 3-12", ((Vv.p_t45 >= 3) &
                                            (Vv.p_t45 < 12)).values)):
            s = Vv[Vv.sel & mask]
            if len(s) < 40:
                continue
            r = lay(s)
            lo, hi = boot(r, s.match_id.values)
            star = "  *" if lo > 0 else ""
            print(f"  {lab:<34}{window:<11}n={len(s):>5,}  "
                  f"ROI {r.mean():>+7.2%}  [{lo:+.2%}, {hi:+.2%}]  "
                  f"liab {r.sum()/(s.p_t45-1).sum():>+6.2%}{star}")
        print(f"      (discovery selection rate {hit_d:.3f}, target {TAU})")

    # ---- head to head on the rows where 1 and 2 disagree
    print()
    print("=" * 76)
    print("WHERE share-BASED AND lambda*share-BASED RULES DISAGREE")
    print("=" * 76)
    a = results["1. share | odds  (current rule)"].sel.values
    b = results["2. lambda_op x share | odds"].sel.values
    V2 = V.copy()
    for lab, m in (("share lays, lambda*share skips", a & ~b),
                   ("lambda*share lays, share skips", b & ~a)):
        s = V2[m]
        if len(s) < 30:
            continue
        r = lay(s)
        print(f"  {lab:<34}n={len(s):>5,}  ROI {r.mean():>+7.2%}  "
              f"strike {s.scored.mean():.4f} vs implied {(1/s.p_t45).mean():.4f}  "
              f"mean lambda {s.lam_team.mean():.2f}")

    # ---- is the lambda coefficient in variant 4 doing anything?
    print()
    print("=" * 76)
    print("DOES THE LAMBDA TERM CHANGE THE CUTOFF MUCH?")
    print("=" * 76)
    beta4 = fit_quantile(basis2(D.p_t45.values, D.lam_team.values),
                         np.log(D.xg_share.values))
    print(f"  {'odds':>6}{'lam=0.9':>10}{'lam=1.4':>10}{'lam=2.2':>10}{'ratio':>8}")
    for o in (3, 5, 8, 12, 20):
        cs = [float(np.exp(basis2(np.array([o]), np.array([L])) @ beta4)[0])
              for L in (0.9, 1.4, 2.2)]
        print(f"  {o:>6}{cs[0]:>10.4f}{cs[1]:>10.4f}{cs[2]:>10.4f}"
              f"{cs[2]/cs[0]:>8.2f}")

    print()
    print("  by validation season, best variant vs current:")
    for lab in ("1. share | odds  (current rule)", "2. lambda_op x share | odds",
                "4. share | (odds, lambda)"):
        Vv = results[lab]
        s = Vv[Vv.sel & (Vv.p_t45 >= 3) & (Vv.p_t45 < 12)]
        by = " ".join(f"{y}:{lay(g).mean():+.1%}" for y, g in s.groupby("season"))
        print(f"    {lab:<34}{by}")


if __name__ == "__main__":
    main()
