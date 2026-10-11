#!/usr/bin/env python3
"""
Is there a BACKING edge on high xG share, mirroring the lay on low share?

THE PRIOR EXPECTATION IS THAT THERE IS NOT, and the reason is arithmetic
rather than empirical. The fitted xG-share coefficient is +0.117 in log-odds
per standard deviation. At a typical implied probability that is roughly a
10% relative move. The market's overround on this book runs about 14%
(2.833 summed implied against 2.484 actual distinct scorers). A signal
worth 10% cannot clear a 12-14% toll when backing, but the SAME signal pays
that toll to you when laying. So a symmetric signal produces an asymmetric
edge, and the lay side should clear while the back side does not.

That is a prediction, so it is worth testing rather than asserting: if a
backing edge does show up somewhere it would mean the signal is locally much
larger than its average, which would be worth knowing.

Tested per odds band, with the same walk-forward out-of-sample frame, the
same match-clustered CIs, and season splits.
"""
import numpy as np
import pandas as pd

COMMISSION = 0.05
rng = np.random.default_rng(23)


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


def back(s):
    return np.where(s.scored == 1, (s.p_t45 - 1) * (1 - COMMISSION), -1.0)


def lay(s):
    return np.where(s.scored == 1, -(s.p_t45 - 1), 1.0 * (1 - COMMISSION))


def main():
    W = pd.read_csv("walkforward_starters.csv")
    print(f"walk-forward starter rows: {len(W):,}, "
          f"seasons {W.season.min()}-{W.season.max()}")

    # the toll, measured
    per_match = W.groupby("match_id").imp45.sum()
    print(f"\nmarket overround on these books: summed implied "
          f"{per_match.mean():.3f} per match across priced starters")

    print()
    print("=" * 78)
    print("1.  BACK vs LAY, top and bottom xG-share quintile, by odds band")
    print("=" * 78)
    print("  quintiles are taken WITHIN odds band, so this is not a price bet.")
    print(f"  {'band':<12}{'share':<9}{'n':>7}{'implied':>9}{'strike':>9}"
          f"{'BACK ROI':>11}{'back 95% CI':>22}")
    for b, g in W.groupby("band", observed=True):
        for q, lab in ((4, "Q5 high"), (0, "Q1 low")):
            s = g[g.share_q == q]
            if len(s) < 60:
                continue
            r = back(s)
            lo, hi = boot(r, s.match_id.values)
            star = "  *" if lo > 0 else ""
            print(f"  {str(b):<12}{lab:<9}{len(s):>7,}{s.imp45.mean():>9.4f}"
                  f"{s.scored.mean():>9.4f}{r.mean():>+11.2%}"
                  f"{f'[{lo:+.2%}, {hi:+.2%}]':>22}{star}")

    print()
    print("=" * 78)
    print("2.  THE ONE THAT LOOKED PROMISING: odds 8-12, top share quintile")
    print("=" * 78)
    s = W[(W.p_t45 >= 8) & (W.p_t45 < 12) & (W.share_q == 4)]
    r = back(s)
    lo, hi = boot(r, s.match_id.values)
    print(f"  n={len(s):,}  implied {s.imp45.mean():.4f}  actual "
          f"{s.scored.mean():.4f}  BACK ROI {r.mean():+.2%} [{lo:+.2%}, {hi:+.2%}]")
    print("  by season:")
    for y, gg in s.groupby("season"):
        if len(gg) < 20:
            continue
        rr = back(gg)
        print(f"    {y}  n={len(gg):>4,}  ROI {rr.mean():>+8.2%}  "
              f"strike {gg.scored.mean():.4f}  implied {gg.imp45.mean():.4f}")

    print()
    print("=" * 78)
    print("3.  TOP DECILE instead of quintile -- is the signal stronger at the tail?")
    print("=" * 78)
    W["share_d"] = W.groupby("band", observed=True)["xg_share"].transform(
        lambda s: pd.qcut(s, 10, labels=False, duplicates="drop"))
    print(f"  {'band':<12}{'n':>7}{'implied':>9}{'strike':>9}{'BACK ROI':>11}"
          f"{'95% CI':>22}")
    for b, g in W.groupby("band", observed=True):
        s = g[g.share_d == 9]
        if len(s) < 50:
            continue
        r = back(s)
        lo, hi = boot(r, s.match_id.values)
        star = "  *" if lo > 0 else ""
        print(f"  {str(b):<12}{len(s):>7,}{s.imp45.mean():>9.4f}"
              f"{s.scored.mean():>9.4f}{r.mean():>+11.2%}"
              f"{f'[{lo:+.2%}, {hi:+.2%}]':>22}{star}")

    print()
    print("=" * 78)
    print("4.  WHY THE ASYMMETRY -- the same signal, both sides")
    print("=" * 78)
    print("  For a group, 'edge' in probability terms is actual - implied.")
    print("  Backing needs edge > 0 AFTER the implied price already contains")
    print("  the overround; laying is PAID that overround.")
    print(f"  {'group':<34}{'implied':>9}{'actual':>9}{'edge':>9}"
          f"{'BACK':>10}{'LAY':>10}")
    for lab, s in (("odds 3-12, share Q1 (the rule)",
                    W[(W.p_t45 >= 3) & (W.p_t45 < 12) & (W.share_q == 0)]),
                   ("odds 3-12, share Q5",
                    W[(W.p_t45 >= 3) & (W.p_t45 < 12) & (W.share_q == 4)]),
                   ("odds 3-12, all starters",
                    W[(W.p_t45 >= 3) & (W.p_t45 < 12)])):
        e = s.scored.mean() - s.imp45.mean()
        print(f"  {lab:<34}{s.imp45.mean():>9.4f}{s.scored.mean():>9.4f}"
              f"{e:>+9.4f}{back(s).mean():>+10.2%}{lay(s).mean():>+10.2%}")
    print()
    print("  the Q5 group's actual strike is ABOVE implied -- the signal is")
    print("  real and points the way the coefficient said -- but the margin is")
    print("  too small to pay the backing toll.")

    print()
    print("=" * 78)
    print("5.  DOES STACKING HELP THE BACK SIDE? high share + other positives")
    print("=" * 78)
    cands = W[(W.p_t45 >= 3) & (W.p_t45 < 12)]
    combos = [
        ("share Q5", cands[cands.share_q == 4]),
        ("share Q5 + penalty taker", cands[(cands.share_q == 4) &
                                           (cands.h_pen_att > 0.05)]),
        ("share Q5 + strong team (lam>1.6)", cands[(cands.share_q == 4) &
                                                   (cands.lam_team > 1.6)]),
        ("share Q5 + full-90 type (exp min>85)",
         cands[(cands.share_q == 4) & (cands.exp_min_new > 85)]),
        ("share Q5 + pen + strong team",
         cands[(cands.share_q == 4) & (cands.h_pen_att > 0.05) &
               (cands.lam_team > 1.6)]),
    ]
    print(f"  {'rule':<40}{'n':>7}{'implied':>9}{'strike':>9}"
          f"{'BACK ROI':>11}{'95% CI':>22}")
    for lab, s in combos:
        if len(s) < 50:
            print(f"  {lab:<40}{len(s):>7,}   too few")
            continue
        r = back(s)
        lo, hi = boot(r, s.match_id.values)
        star = "  *" if lo > 0 else ""
        print(f"  {lab:<40}{len(s):>7,}{s.imp45.mean():>9.4f}"
              f"{s.scored.mean():>9.4f}{r.mean():>+11.2%}"
              f"{f'[{lo:+.2%}, {hi:+.2%}]':>22}{star}")
    print()
    print("  NOTE: five combinations tested here on top of everything earlier.")
    print("  Any single 'hit' at 5% is expected by chance roughly once per 20")
    print("  tests, and nothing here was pre-registered, so a lone starred row")
    print("  in this section should be treated as a hypothesis, not a finding.")


if __name__ == "__main__":
    main()
