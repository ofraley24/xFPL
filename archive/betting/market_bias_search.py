#!/usr/bin/env python3
"""
Where is the market biased? Starters only, T-45 and closing.

THE ARGUMENT THIS RESPONDS TO. The rebuilt model's information coefficient
against the market is +0.33 with a CI clear of zero. That means it carries
information the price does not, so an edge should exist SOMEWHERE. The
previous test failed to find it, but that test was a bad instrument: an
under-dispersed model makes "back where p_model/p_market - 1 > 10%" select
longshots mechanically, regardless of whether the model knows anything.

Two better instruments are used here.

1. RESIDUAL ANALYSIS. Fit outcome ~ logit(market) + feature. A feature with
   a coefficient whose CI excludes zero is something the market is not fully
   pricing. This asks directly "which of our inputs does the price miss",
   rather than asking the model as a whole to beat the price.

2. THE FITTED BLEND. The right way to harvest orthogonal information is the
   recalibrated combination of market and model, not the raw model. Fitted
   on train seasons, applied unchanged to held-out seasons.

STARTERS ONLY, because that is where the liquidity is -- and the earlier
staleness work showed benched runners' prices are frequently hours old,
while starters' median T-45 price age is 5 minutes.

MULTIPLE TESTING IS REAL. Eight features are tested below. At 5% that is
roughly a 1-in-3 chance of one spurious "finding", so nothing is believed
on the in-sample test alone: everything that survives is then required to
hold on held-out seasons, and that is the number that counts.

P&L USES RAW ODDS, never devigged probabilities, so the overround is paid
exactly as it would be in practice.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

COMMISSION = 0.05
rng = np.random.default_rng(7)
TRAIN_END = pd.Timestamp("2023-08-01")   # fit here, test after


def logit(p):
    return np.log(np.clip(p, 1e-6, 1 - 1e-6) / (1 - np.clip(p, 1e-6, 1 - 1e-6)))


def clustered_ci(fit_fn, X, y, groups, n=300, idx=1):
    uniq = np.unique(groups)
    pos = {k: np.where(groups == k)[0] for k in uniq}
    out = []
    for _ in range(n):
        s = rng.choice(uniq, len(uniq), replace=True)
        m = np.concatenate([pos[k] for k in s])
        try:
            out.append(fit_fn(X[m], y[m])[idx])
        except Exception:
            pass
    return np.percentile(out, [2.5, 97.5])


def fit_coefs(X, y):
    return LogisticRegression(max_iter=1000, C=1e6).fit(X, y).coef_[0]


def boot_mean(v, g, n=1500):
    s = pd.Series(v).groupby(g)
    su, cn = s.sum().values, s.count().values
    i = np.arange(len(su))
    o = []
    for _ in range(n):
        k = rng.choice(i, len(i), replace=True)
        c = cn[k].sum()
        o.append(su[k].sum() / c if c else np.nan)
    return np.nanpercentile(o, [2.5, 97.5])


def load():
    R = pd.read_csv("rebuilt_scorer_predictions.csv")
    tl = pd.read_csv("scorer_timeline_joined.csv")
    tl = tl[["match_id", "player_id", "p_t45", "p_t0", "age_t45", "mdate"]].dropna(
        subset=["match_id", "player_id"])
    tl["match_id"] = tl.match_id.astype(int)
    tl["player_id"] = tl.player_id.astype(int)
    d = R.merge(tl.drop_duplicates(["match_id", "player_id"]),
                on=["match_id", "player_id"], how="inner")
    d["mdate"] = pd.to_datetime(d.mdate)
    d = d[d.is_starter].copy()                     # LIQUIDITY: starters only
    d = d[d.p_t45.notna() & (d.p_t45 > 1.01) & d.p_t0.notna() & (d.p_t0 > 1.01)]
    d["imp45"] = 1.0 / d.p_t45
    d["imp0"] = 1.0 / d.p_t0
    # substitute risk: how much of a full 90 the model expects him to play
    d["min_frac"] = d.exp_min_new / 90.0
    d["log_lam"] = np.log(d.lam_team.clip(0.2, 5))
    return d


FEATURES = [
    ("expected minutes / 90  (sub risk)", "min_frac"),
    ("player xG share of team", "xg_share"),
    ("starter xG share sum", "starter_share_sum"),
    ("log team lambda", "log_lam"),
    ("penalty propensity", "h_pen_att"),
    ("lagged npxG per 90", "h_npxg90"),
    ("denominator norm factor", "norm_new"),
    ("model logit (whole model)", "_model"),
]


def main():
    d = load()
    print(f"STARTERS with both prices: {len(d):,} rows, "
          f"{d.match_id.nunique():,} matches")
    print(f"  {d.mdate.min().date()} .. {d.mdate.max().date()}   "
          f"strike {d.scored.mean():.4f}   median T-45 price age "
          f"{d.age_t45.median():.1f} min")
    tr, te = d[d.mdate < TRAIN_END], d[d.mdate >= TRAIN_END]
    print(f"  train {len(tr):,} rows  |  test {len(te):,} rows "
          f"(from {TRAIN_END.date()})")

    for snap, lab in (("imp45", "T-45"), ("imp0", "CLOSING")):
        print()
        print("=" * 78)
        print(f"1.  MARKET CALIBRATION BY FEATURE QUINTILE  ({lab} price)")
        print("=" * 78)
        print("  'err' = actual strike rate minus raw implied probability.")
        print("  The overround makes err negative on average; what matters is")
        print("  whether it TRENDS across the quintiles of a feature.")
        for name, col in FEATURES:
            if col == "_model":
                continue
            x = d.copy()
            try:
                x["q"] = pd.qcut(x[col], 5, labels=False, duplicates="drop")
            except Exception:
                continue
            g = x.groupby("q").apply(
                lambda t: pd.Series({"n": len(t), "imp": t[snap].mean(),
                                     "act": t.scored.mean(),
                                     "err": t.scored.mean() - t[snap].mean()}),
                include_groups=False)
            trend = g.err.iloc[-1] - g.err.iloc[0]
            print(f"\n  {name}   (Q5 err - Q1 err = {trend:+.4f})")
            print("    " + "  ".join(
                f"Q{i+1}:{g.err.iloc[i]:+.4f}" for i in range(len(g))))

    print()
    print("=" * 78)
    print("2.  FORMAL TEST   outcome ~ logit(market) + feature")
    print("=" * 78)
    print("  standardised features, so coefficients are comparable.")
    print("  a CI clear of zero = information the price does not contain.")
    for snap, lab in (("imp45", "T-45"), ("imp0", "CLOSING")):
        print(f"\n  --- {lab} ---")
        print(f"    {'feature':<38}{'coef':>9}{'95% CI':>24}")
        y = d.scored.values
        mids = d.match_id.values
        for name, col in FEATURES:
            v = logit(d.p_new.values) if col == "_model" else d[col].values
            v = (v - v.mean()) / (v.std() + 1e-12)
            X = np.column_stack([logit(d[snap].values), v])
            c = fit_coefs(X, y)[1]
            lo, hi = clustered_ci(fit_coefs, X, y, mids)
            flag = "  *" if lo > 0 or hi < 0 else ""
            print(f"    {name:<38}{c:>+9.4f}"
                  f"{f'[{lo:+.4f}, {hi:+.4f}]':>24}{flag}")

    # ------------------------------------------------------------------ blend
    print()
    print("=" * 78)
    print("3.  THE FITTED BLEND, train -> held-out test")
    print("=" * 78)
    for snap, lab in (("imp45", "T-45"), ("imp0", "CLOSING")):
        Xtr = np.column_stack([logit(tr[snap].values), logit(tr.p_new.values)])
        clf = LogisticRegression(max_iter=1000, C=1e6).fit(Xtr, tr.scored.values)
        Xte = np.column_stack([logit(te[snap].values), logit(te.p_new.values)])
        pb = clf.predict_proba(Xte)[:, 1]
        t = te.copy()
        t["p_blend"] = pb
        odds = t.p_t45.values if snap == "imp45" else t.p_0 if False else (
            t.p_t45.values if snap == "imp45" else t.p_t0.values)
        t["odds"] = odds
        print(f"\n  --- {lab} ---   train coefs: market "
              f"{clf.coef_[0][0]:+.3f}, model {clf.coef_[0][1]:+.3f}")
        print(f"    blend vs market on test: log loss "
              f"{-np.mean(t.scored*np.log(pb)+(1-t.scored)*np.log(1-pb)):.5f} "
              f"vs {-np.mean(t.scored*np.log(t[snap])+(1-t.scored)*np.log(1-t[snap])):.5f}"
              f"  (market here is RAW implied, so it carries the overround)")
        t["edge"] = t.p_blend * t.odds - 1.0      # expected value per unit staked
        print(f"    {'side':<6}{'EV>':>7}{'bets':>7}{'ROI':>9}{'95% CI':>22}"
              f"{'strike':>8}{'med odds':>9}")
        for thr in (0.0, 0.05, 0.10):
            b = t[t.edge > thr]
            if len(b) >= 40:
                r = np.where(b.scored == 1, (b.odds - 1) * (1 - COMMISSION), -1.0)
                lo, hi = boot_mean(r, b.match_id.values)
                print(f"    {'BACK':<6}{thr:>7.0%}{len(b):>7,}{r.mean():>+9.2%}"
                      f"{f'[{lo:+.2%}, {hi:+.2%}]':>22}{b.scored.mean():>8.3f}"
                      f"{b.odds.median():>9.2f}")
        for thr in (0.0, 0.05, 0.10):
            b = t[t.edge < -thr]
            if len(b) >= 40:
                r = np.where(b.scored == 1, -(b.odds - 1), 1.0 * (1 - COMMISSION))
                lo, hi = boot_mean(r, b.match_id.values)
                liab = (b.odds - 1).sum()
                print(f"    {'LAY':<6}{-thr:>7.0%}{len(b):>7,}{r.mean():>+9.2%}"
                      f"{f'[{lo:+.2%}, {hi:+.2%}]':>22}{b.scored.mean():>8.3f}"
                      f"{b.odds.median():>9.2f}"
                      f"   ROI/liab {r.sum()/liab:+.2%}")

    d.to_csv("starters_market_bias.csv", index=False)
    print("\nsaved -> starters_market_bias.csv")


if __name__ == "__main__":
    main()
