#!/usr/bin/env python3
"""
Can the bid-ask spread wipe out the lay edge?

WHY THE CONCERN IS WELL FOUNDED. The backtest prices every bet at the last
traded price. To LAY you must take the offer on the lay side, which sits
ABOVE the last trade, and laying at a higher price is strictly worse: at 6.4
instead of 6.2 you still win one unit when he fails to score, but you pay
5.4 instead of 5.2 when he does. So the realised edge is the backtest edge
minus whatever it costs to cross the spread.

THE SPREAD IS NOT CONTINUOUS. Betfair quotes on a fixed tick ladder, so the
minimum possible spread is ONE TICK, and a tick is a large fraction of the
price in exactly the range this strategy trades:

    odds 3-4    tick 0.05    1.4% of price
    odds 4-6    tick 0.10    2.0%
    odds 6-10   tick 0.20    2.5%   <- the median bet sits here
    odds 10-20  tick 0.50    3.3%

WHAT THIS COMPUTES. The realised ROI when laying at LTP + k ticks, for
k = 0, 0.5, 1, 1.5, 2, 3, and the breakeven k. That answers the question in
the only units that matter: how many ticks of slippage the edge can absorb
before it is gone.

One tick costs roughly q * tick per unit staked, where q is the strike rate
-- it is paid only when the player scores. That is why a fat losing tail and
a wide spread compound.
"""
import numpy as np
import pandas as pd

COMMISSION = 0.05
SPLIT = pd.Timestamp("2024-07-01")
rng = np.random.default_rng(77)

# Betfair price ladder: (upper bound, increment)
LADDER = [(2, 0.01), (3, 0.02), (4, 0.05), (6, 0.1), (10, 0.2),
          (20, 0.5), (30, 1.0), (50, 2.0), (100, 5.0), (1000, 10.0)]


def tick_size(p):
    for hi, inc in LADDER:
        if p < hi:
            return inc
    return 10.0


def add_ticks(p, k):
    """Move a price k ticks up the ladder (k may be fractional)."""
    out = np.empty_like(p, dtype=float)
    for i, v in enumerate(p):
        x = float(v)
        whole, frac = int(np.floor(k)), k - int(np.floor(k))
        for _ in range(whole):
            x += tick_size(x)
        if frac:
            x += tick_size(x) * frac
        out[i] = x
    return out


def boot(v, g, n=1500):
    s = pd.Series(v).groupby(g)
    su, cn = s.sum().values, s.count().values
    i = np.arange(len(su))
    o = []
    for _ in range(n):
        kk = rng.choice(i, len(i), replace=True)
        c = cn[kk].sum()
        o.append(su[kk].sum() / c if c else np.nan)
    return np.nanpercentile(o, [2.5, 97.5])


def main():
    import json
    d = pd.read_csv("starters_market_bias.csv")
    d["mdate"] = pd.to_datetime(d.mdate)
    cfg = json.load(open("lay_rule_smooth.json"))
    beta = np.array(cfg["beta"]); KN = np.array(cfg["knots_log_odds"])

    def basis(o):
        x = np.log(np.clip(o, 1.01, None))
        return np.column_stack([np.ones_like(x), x] +
                               [np.clip(x - k, 0, None) for k in KN])
    d["cut"] = np.exp(basis(d.p_t45.values) @ beta)
    V = d[d.mdate >= SPLIT]
    sel = V[(V.xg_share < V.cut) & (V.p_t45 >= 3) & (V.p_t45 < 12)].copy()
    print(f"validation bets: {len(sel):,}  median odds {sel.p_t45.median():.2f}  "
          f"strike {sel.scored.mean():.4f}")

    print()
    print("=" * 74)
    print("1.  WHAT ONE TICK IS WORTH, ACROSS THE BETS WE ACTUALLY PLACE")
    print("=" * 74)
    sel["tick"] = [tick_size(p) for p in sel.p_t45]
    sel["tick_pct_price"] = sel.tick / sel.p_t45
    sel["tick_pct_liab"] = sel.tick / (sel.p_t45 - 1)
    sel["ob"] = pd.cut(sel.p_t45, [3, 4, 6, 8, 10, 12])
    t = sel.groupby("ob", observed=True).agg(
        n=("tick", "size"), tick=("tick", "first"),
        med_odds=("p_t45", "median"),
        pct_of_price=("tick_pct_price", "mean"),
        pct_of_liability=("tick_pct_liab", "mean"))
    print(t.round(4).to_string())

    print()
    print("=" * 74)
    print("2.  ROI WHEN LAYING AT LTP + k TICKS")
    print("=" * 74)
    print("  k=0 is the backtest assumption (lay at the last traded price).")
    print("  k=1 means the lay side sits one tick above the last trade.")
    print(f"  {'k ticks':<10}{'mean lay odds':>15}{'ROI/stake':>12}"
          f"{'95% CI':>22}{'ROI/liability':>15}")
    curve = []
    for k in (0, 0.5, 1, 1.5, 2, 3, 4):
        px = add_ticks(sel.p_t45.values, k)
        r = np.where(sel.scored == 1, -(px - 1), 1.0 * (1 - COMMISSION))
        lo, hi = boot(r, sel.match_id.values)
        liab = (px - 1).sum()
        curve.append({"k": k, "roi": float(r.mean()),
                      "roi_liab": float(r.sum() / liab),
                      "lo": float(lo), "hi": float(hi)})
        print(f"  {k:<10}{px.mean():>15.3f}{r.mean():>+12.2%}"
              f"{f'[{lo:+.2%}, {hi:+.2%}]':>22}{r.sum()/liab:>+15.2%}")

    # breakeven k by bisection on the mean
    def roi_at(k):
        px = add_ticks(sel.p_t45.values, k)
        return np.where(sel.scored == 1, -(px - 1), 1.0 * (1 - COMMISSION)).mean()
    a, b = 0.0, 40.0
    if roi_at(b) < 0:
        for _ in range(60):
            m = (a + b) / 2
            if roi_at(m) > 0:
                a = m
            else:
                b = m
        be = (a + b) / 2
        print(f"\n  BREAKEVEN: the edge survives up to {be:.1f} ticks of slippage.")
        px = add_ticks(sel.p_t45.values, be)
        print(f"  At that point the mean lay price is {px.mean():.2f} "
              f"against a last-traded mean of {sel.p_t45.mean():.2f} "
              f"({px.mean()/sel.p_t45.mean()-1:+.1%}).")

    # where is the CI still clear of zero?
    safe = [c for c in curve if c["lo"] > 0]
    if safe:
        print(f"  CI still excludes zero up to k = {max(c['k'] for c in safe)} ticks.")

    print()
    print("=" * 74)
    print("3.  THE SAME QUESTION IN PROBABILITY TERMS")
    print("=" * 74)
    q = sel.scored.mean()
    imp = (1 / sel.p_t45).mean()
    print(f"  realised strike rate      {q:.4f}")
    print(f"  mean implied at LTP       {imp:.4f}")
    print(f"  edge in probability       {imp - q:+.4f}  ({(imp-q)/imp:+.1%} relative)")
    for k in (1, 2, 3):
        px = add_ticks(sel.p_t45.values, k)
        imp_k = (1 / px).mean()
        print(f"  implied at LTP+{k} tick{'s' if k>1 else ' '}      {imp_k:.4f}"
              f"   edge {imp_k - q:+.4f}")
    print("\n  crossing the spread LOWERS the implied probability you lay at,")
    print("  which is what eats the edge: you are paid the same 1 unit but")
    print("  risk more when he scores.")

    print()
    print("=" * 74)
    print("4.  DOES THE COST FALL UNEVENLY ACROSS THE ODDS RANGE?")
    print("=" * 74)
    print(f"  {'odds band':<12}{'n':>6}{'ROI k=0':>10}{'ROI k=1':>10}"
          f"{'ROI k=2':>10}{'cost/tick':>11}")
    for ob, g in sel.groupby("ob", observed=True):
        if len(g) < 40:
            continue
        rs = []
        for k in (0, 1, 2):
            px = add_ticks(g.p_t45.values, k)
            rs.append(np.where(g.scored == 1, -(px - 1), 1.0 * (1 - COMMISSION)).mean())
        print(f"  {str(ob):<12}{len(g):>6,}{rs[0]:>+10.2%}{rs[1]:>+10.2%}"
              f"{rs[2]:>+10.2%}{(rs[0]-rs[1]):>+11.2%}")

    json.dump(curve, open("spread_curve.json", "w"), indent=1)
    print("\nsaved -> spread_curve.json")


if __name__ == "__main__":
    main()
