#!/usr/bin/env python3
"""
Evidence that the market under-prices xG share, with proper scoring metrics.

THE CLAIM, STATED PRECISELY. Conditional on the market price, a starter's
share of his team's expected open-play goals still predicts whether he
scores. Equivalently: the price does not fully incorporate WHO within a team
carries its chances, so for a given price a low-share player scores less
often than a high-share one. There is, in effect, a minimum share required
to justify a given price.

This is a statement about CONDITIONAL information, so every test here
controls for the market price. A raw association between share and scoring
would be trivial (of course strikers score more); the question is whether
anything is left after the price has had its say.

Everything is fitted on DISCOVERY (< 2024-07-01) and scored on VALIDATION,
so all metrics below are out-of-sample.
"""
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

SPLIT = pd.Timestamp("2024-07-01")
rng = np.random.default_rng(1234)
OUT = "/home/claude/work/evidence"
import os
os.makedirs(OUT, exist_ok=True)


def lg(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def logloss(y, p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def brier_decomp(y, p, bins=12):
    """Murphy decomposition: Brier = reliability - resolution + uncertainty."""
    y = np.asarray(y, float); p = np.asarray(p, float)
    obar = y.mean()
    edges = np.quantile(p, np.linspace(0, 1, bins + 1))
    edges[0] -= 1e-9; edges[-1] += 1e-9
    idx = np.digitize(p, edges) - 1
    rel = res = 0.0
    for k in range(bins):
        m = idx == k
        if m.sum() == 0:
            continue
        nk = m.sum() / len(y)
        rel += nk * (p[m].mean() - y[m].mean()) ** 2
        res += nk * (y[m].mean() - obar) ** 2
    unc = obar * (1 - obar)
    return {"brier": float(np.mean((p - y) ** 2)), "reliability": float(rel),
            "resolution": float(res), "uncertainty": float(unc)}


def cluster_ci(fn, n_boot, groups, *arrays):
    uniq = np.unique(groups)
    pos = {k: np.where(groups == k)[0] for k in uniq}
    out = []
    for _ in range(n_boot):
        k = rng.choice(uniq, len(uniq), replace=True)
        m = np.concatenate([pos[x] for x in k])
        try:
            out.append(fn(*[a[m] for a in arrays]))
        except Exception:
            pass
    return np.percentile(out, [2.5, 97.5])


def main():
    d = pd.read_csv("starters_market_bias.csv")
    d["mdate"] = pd.to_datetime(d.mdate)
    d["imp"] = 1.0 / d.p_t45
    D, V = d[d.mdate < SPLIT].copy(), d[d.mdate >= SPLIT].copy()
    res = {"n_disc": len(D), "n_val": len(V),
           "matches_val": int(V.match_id.nunique()),
           "base_rate_val": float(V.scored.mean())}
    print(f"discovery {len(D):,} | validation {len(V):,} "
          f"({V.match_id.nunique():,} matches), base rate {V.scored.mean():.4f}")

    # ---------------------------------------------------------------- 1. model
    # market-only benchmark: recalibrate the price on discovery so the
    # comparison is not won merely by removing the overround
    m0 = LogisticRegression(max_iter=1000, C=1e6).fit(lg(D.imp.values).reshape(-1, 1),
                                                      D.scored.values)
    sh_mu, sh_sd = D.xg_share.mean(), D.xg_share.std()
    zsh = lambda f: ((f.xg_share.values - sh_mu) / sh_sd)
    X1d = np.column_stack([lg(D.imp.values), zsh(D)])
    m1 = LogisticRegression(max_iter=1000, C=1e6).fit(X1d, D.scored.values)

    p0 = m0.predict_proba(lg(V.imp.values).reshape(-1, 1))[:, 1]
    p1 = m1.predict_proba(np.column_stack([lg(V.imp.values), zsh(V)]))[:, 1]
    praw = V.imp.values

    res["coef_share"] = float(m1.coef_[0][1])
    res["coef_market"] = float(m1.coef_[0][0])

    def coef_fn(X, y):
        return LogisticRegression(max_iter=300, C=1e6).fit(X, y).coef_[0][1]
    lo, hi = cluster_ci(lambda X, y: coef_fn(X, y), 400, V.match_id.values,
                        np.column_stack([lg(V.imp.values), zsh(V)]),
                        V.scored.values)
    res["coef_share_val_ci"] = [float(lo), float(hi)]
    cval = coef_fn(np.column_stack([lg(V.imp.values), zsh(V)]), V.scored.values)
    res["coef_share_val"] = float(cval)
    print(f"\nshare coefficient (per 1 SD), fitted on validation: "
          f"{cval:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]")

    # ------------------------------------------------------- 2. scoring metrics
    print("\n" + "=" * 74)
    print("OUT-OF-SAMPLE SCORING METRICS (validation)")
    print("=" * 74)
    rows = []
    for lab, p in (("market, raw implied", praw),
                   ("market, recalibrated", p0),
                   ("market + xG share", p1)):
        bd = brier_decomp(V.scored.values, p)
        auc = roc_auc_score(V.scored.values, p)
        rows.append({"model": lab, "log_loss": logloss(V.scored.values, p),
                     "auc": float(auc), **bd})
    T = pd.DataFrame(rows)
    T["d_logloss"] = T.log_loss - T.log_loss.iloc[1]
    T["brier_skill_vs_mkt"] = 1 - T.brier / T.brier.iloc[1]
    print(T.round(5).to_string(index=False))
    res["metrics"] = T.to_dict("records")

    # bootstrap the log-loss improvement
    def dll(y, a, b):
        return logloss(y, a) - logloss(y, b)
    lo2, hi2 = cluster_ci(lambda y, a, b: dll(y, a, b), 800, V.match_id.values,
                          V.scored.values, p0, p1)
    res["dlogloss_ci"] = [float(lo2), float(hi2)]
    print(f"\nlog-loss improvement from adding share: "
          f"{logloss(V.scored.values, p0) - logloss(V.scored.values, p1):+.5f}"
          f"  95% CI [{lo2:+.5f}, {hi2:+.5f}]")

    # likelihood-ratio test
    ll0 = -logloss(V.scored.values, p0) * len(V)
    ll1 = -logloss(V.scored.values, p1) * len(V)
    lr = 2 * (ll1 - ll0)
    from scipy.stats import chi2
    res["lr_stat"] = float(lr)
    res["lr_p"] = float(chi2.sf(lr, 1))
    print(f"likelihood-ratio test (1 df): chi2 = {lr:.2f}, p = {chi2.sf(lr,1):.3e}")

    # ------------------------------------------ 3. calibration by share stratum
    print("\n" + "=" * 74)
    print("MARKET CALIBRATION BY xG-SHARE TERCILE, WITHIN PRICE BIN")
    print("=" * 74)
    V["pb"] = pd.qcut(V.imp, 5, duplicates="drop")
    V["sq"] = V.groupby("pb", observed=True).xg_share.transform(
        lambda s: pd.qcut(s, 3, labels=["low", "mid", "high"], duplicates="drop"))
    grid = []
    for (pb, sq), g in V.groupby(["pb", "sq"], observed=True):
        if len(g) < 40:
            continue
        se = np.sqrt(g.scored.mean() * (1 - g.scored.mean()) / len(g))
        grid.append({"price_bin": str(pb), "implied_mid": float(g.imp.mean()),
                     "share_tercile": str(sq), "n": len(g),
                     "implied": float(g.imp.mean()),
                     "actual": float(g.scored.mean()), "se": float(se),
                     "err": float(g.scored.mean() - g.imp.mean())})
    G = pd.DataFrame(grid)
    print(G.pivot(index="price_bin", columns="share_tercile",
                  values="err").round(4).to_string())
    res["calibration_grid"] = G.to_dict("records")

    # ------------------------------------------- 4. residual vs share, binned
    V["sdec"] = pd.qcut(V.xg_share, 10, labels=False, duplicates="drop")
    rv = []
    for k, g in V.groupby("sdec"):
        se = np.sqrt(g.scored.mean() * (1 - g.scored.mean()) / len(g))
        rv.append({"decile": int(k) + 1, "share_mid": float(g.xg_share.median()),
                   "n": len(g), "implied": float(g.imp.mean()),
                   "actual": float(g.scored.mean()),
                   "err": float(g.scored.mean() - g.imp.mean()), "se": float(se)})
    R = pd.DataFrame(rv)
    print("\n" + "=" * 74)
    print("MARKET ERROR BY xG-SHARE DECILE (validation)")
    print("=" * 74)
    print(R.round(4).to_string(index=False))
    res["share_deciles"] = R.to_dict("records")

    # ------------------------------------------------- 5. the cutoff function
    cfg = json.load(open("lay_rule_smooth.json"))
    beta = np.array(cfg["beta"]); KN = np.array(cfg["knots_log_odds"])

    def basis(o):
        x = np.log(np.clip(o, 1.01, None))
        return np.column_stack([np.ones_like(x), x] +
                               [np.clip(x - k, 0, None) for k in KN])
    og = np.geomspace(2.0, 60.0, 60)
    res["cutoff_curve"] = [{"odds": float(o), "cutoff": float(c)} for o, c in
                           zip(og, np.exp(basis(og) @ beta))]
    # empirical 20th pct in fine odds bins, for overlay
    D["ob"] = pd.qcut(D.p_t45, 12, duplicates="drop")
    emp = D.groupby("ob", observed=True).agg(
        odds=("p_t45", "median"), q20=("xg_share", lambda s: s.quantile(.2)),
        n=("xg_share", "size"))
    res["cutoff_empirical"] = [{"odds": float(r.odds), "q20": float(r.q20),
                                "n": int(r.n)} for r in emp.itertuples()]

    # ------------------------------- 6. strike rate vs share, at matched price
    print("\n" + "=" * 74)
    print("STRIKE RATE vs IMPLIED, BY SHARE, AT MATCHED PRICE (validation)")
    print("=" * 74)
    band = V[(V.p_t45 >= 3) & (V.p_t45 < 12)].copy()
    band["sq5"] = pd.qcut(band.xg_share, 5, labels=False, duplicates="drop")
    bb = []
    for k, g in band.groupby("sq5"):
        se = np.sqrt(g.scored.mean() * (1 - g.scored.mean()) / len(g))
        bb.append({"quintile": int(k) + 1, "n": len(g),
                   "share_med": float(g.xg_share.median()),
                   "implied": float(g.imp.mean()),
                   "actual": float(g.scored.mean()), "se": float(se),
                   "ratio": float(g.scored.mean() / g.imp.mean())})
    B = pd.DataFrame(bb)
    print(B.round(4).to_string(index=False))
    res["matched_price_band"] = B.to_dict("records")

    json.dump(res, open(f"{OUT}/evidence.json", "w"), indent=1)
    print(f"\nsaved -> {OUT}/evidence.json")


if __name__ == "__main__":
    main()
