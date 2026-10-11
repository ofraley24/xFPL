#!/usr/bin/env python3
"""
Does the model add anything ONCE FAVOURITE-LONGSHOT BIAS IS CONTROLLED FOR?

The lay result in market_bias_search.py is not what it looked like. Laying
every starter at odds > 10, with no model whatsoever, returns +15.00%; the
blend-selected lays return +13.18%. The blend was selecting 96% of rows. It
was a longshot filter, and the "edge" was the market's favourite-longshot
bias, which needs no model to harvest and which the overround already pays
you for.

But the within-odds-band breakdown showed the model beating the band
baseline by +30.9 points at odds 1-3 and +14.1 at odds 3-5, while adding
nothing at 5+. That is a real pattern or it is multiple testing; it was
found by inspecting the test set, so it cannot be believed on that evidence.

THIS SCRIPT RE-TESTS IT HONESTLY:
  - the blend is refit WALK-FORWARD before each season, so every prediction
    is out-of-sample and the whole 2020-2025 sample is usable rather than
    just the tail;
  - the comparison is always against the SAME-BAND baseline, so nothing is
    credited to longshot bias;
  - the xG-share feature, the one that tested significant, is exploited
    directly as well, since a feature the price misses should pay whether or
    not the whole model does.

Short prices are also where the liquidity is, so if signal survives here it
is the useful kind.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

COMMISSION = 0.05
rng = np.random.default_rng(11)


def lg(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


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


def lay_ret(sub, odds="p_t45"):
    return np.where(sub.scored == 1, -(sub[odds] - 1), 1.0 * (1 - COMMISSION))


def back_ret(sub, odds="p_t45"):
    return np.where(sub.scored == 1, (sub[odds] - 1) * (1 - COMMISSION), -1.0)


def main():
    d = pd.read_csv("starters_market_bias.csv")
    d["mdate"] = pd.to_datetime(d.mdate)
    d["season"] = np.where(d.mdate.dt.month >= 8, d.mdate.dt.year,
                           d.mdate.dt.year - 1)
    d = d.sort_values("mdate")

    # ---------------- walk-forward blend: every row out-of-sample ----------
    rows = []
    for s in sorted(d.season.unique()):
        tr, te = d[d.season < s], d[d.season == s]
        if len(tr) < 3000 or len(te) < 200:
            continue
        clf = LogisticRegression(max_iter=1000, C=1e6).fit(
            np.column_stack([lg(tr.imp45), lg(tr.p_new)]), tr.scored)
        t = te.copy()
        t["p_blend"] = clf.predict_proba(
            np.column_stack([lg(te.imp45), lg(te.p_new)]))[:, 1]
        rows.append(t)
    W = pd.concat(rows)
    W["edge"] = W.p_blend * W.p_t45 - 1.0
    W["band"] = pd.cut(W.p_t45, [1, 3, 5, 8, 12, 20, 1000])
    print(f"walk-forward out-of-sample starter rows: {len(W):,}  "
          f"seasons {W.season.min()}-{W.season.max()}  "
          f"matches {W.match_id.nunique():,}")

    print()
    print("=" * 78)
    print("1.  LAY, MODEL-SELECTED vs SAME-BAND BASELINE  (walk-forward)")
    print("=" * 78)
    print("  the baseline already contains all of the favourite-longshot bias,")
    print("  so only the DIFFERENCE is attributable to the model.")
    print(f"  {'odds band':<13}{'base n':>8}{'base ROI':>10}{'sel n':>8}"
          f"{'sel ROI':>10}{'diff':>9}{'diff 95% CI':>24}")
    for b, g in W.groupby("band", observed=True):
        sel = g[g.edge < -0.10]
        if len(g) < 100 or len(sel) < 60:
            continue
        rb, rs = lay_ret(g), lay_ret(sel)
        # bootstrap the DIFFERENCE, clustered on match
        uniq = np.unique(g.match_id.values)
        posb = {k: np.where(g.match_id.values == k)[0] for k in uniq}
        poss = {k: np.where(sel.match_id.values == k)[0] for k in
                np.unique(sel.match_id.values)}
        diffs = []
        for _ in range(1000):
            k = rng.choice(uniq, len(uniq), replace=True)
            ib = np.concatenate([posb[x] for x in k])
            isx = [poss[x] for x in k if x in poss]
            if not isx:
                continue
            isx = np.concatenate(isx)
            diffs.append(rs[isx].mean() - rb[ib].mean())
        lo, hi = np.percentile(diffs, [2.5, 97.5])
        star = "  *" if lo > 0 else ""
        print(f"  {str(b):<13}{len(g):>8,}{rb.mean():>+10.2%}{len(sel):>8,}"
              f"{rs.mean():>+10.2%}{rs.mean()-rb.mean():>+9.2%}"
              f"{f'[{lo:+.2%}, {hi:+.2%}]':>24}{star}")

    print()
    print("=" * 78)
    print("2.  SHORT PRICES ONLY (odds < 5), where the pattern appeared")
    print("=" * 78)
    sh = W[W.p_t45 < 5]
    print(f"  n={len(sh):,}  strike {sh.scored.mean():.4f}  "
          f"median odds {sh.p_t45.median():.2f}")
    for lab, sub in (("lay ALL short-priced starters", sh),
                     ("lay model-selected (EV < -10%)", sh[sh.edge < -0.10]),
                     ("lay model-selected (EV < -20%)", sh[sh.edge < -0.20])):
        if len(sub) < 40:
            continue
        r = lay_ret(sub)
        lo, hi = boot(r, sub.match_id.values)
        liab = (sub.p_t45 - 1).sum()
        print(f"  {lab:<34}n={len(sub):>6,}  ROI {r.mean():>+7.2%} "
              f"[{lo:+.2%}, {hi:+.2%}]   ROI/liab {r.sum()/liab:+.2%}")
    print()
    print("  by season, model-selected short-price lays (EV < -10%):")
    for s, g in sh[sh.edge < -0.10].groupby("season"):
        if len(g) < 25:
            continue
        r = lay_ret(g)
        print(f"    {s}   n={len(g):>4,}  ROI {r.mean():>+7.2%}")

    # ------------------------------------------------------------ xG share
    print()
    print("=" * 78)
    print("3.  THE xG-SHARE FEATURE, EXPLOITED DIRECTLY")
    print("=" * 78)
    print("  it tested significant at both T-45 (+0.117) and close (+0.099):")
    print("  the market under-rates players carrying a big share of their")
    print("  team's expected goals. So BACK high share, within odds band.")
    W["share_q"] = W.groupby("band", observed=True)["xg_share"].transform(
        lambda s: pd.qcut(s, 5, labels=False, duplicates="drop"))
    print(f"  {'odds band':<13}{'share Q':<9}{'n':>7}{'strike':>9}"
          f"{'back ROI':>10}{'lay ROI':>10}")
    for b, g in W.groupby("band", observed=True):
        if len(g) < 400:
            continue
        for q in (0, 4):
            s = g[g.share_q == q]
            if len(s) < 60:
                continue
            print(f"  {str(b):<13}{('Q1 low' if q == 0 else 'Q5 high'):<9}"
                  f"{len(s):>7,}{s.scored.mean():>9.4f}"
                  f"{back_ret(s).mean():>+10.2%}{lay_ret(s).mean():>+10.2%}")

    print()
    print("  backing top-quintile xG share, short prices only:")
    for lo_, hi_ in ((1, 3), (3, 5), (5, 8)):
        s = W[(W.p_t45 >= lo_) & (W.p_t45 < hi_) & (W.share_q == 4)]
        if len(s) < 60:
            continue
        r = back_ret(s)
        l, h = boot(r, s.match_id.values)
        print(f"    odds {lo_}-{hi_}   n={len(s):>5,}  ROI {r.mean():>+7.2%} "
              f"[{l:+.2%}, {h:+.2%}]  strike {s.scored.mean():.4f}")

    W.to_csv("walkforward_starters.csv", index=False)
    print("\nsaved -> walkforward_starters.csv")


if __name__ == "__main__":
    main()
