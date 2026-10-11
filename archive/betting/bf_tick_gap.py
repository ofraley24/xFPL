#!/usr/bin/env python3
"""
Turn the order-book captures into a haircut, and apply it to the backtest.

THE QUESTION. Every P&L figure in this project assumes a lay was matched at
the last traded price. The recorder captures what was actually on offer. The
difference, in ticks, is a haircut: laying at a LONGER price than last traded
costs the layer, because the same stake carries more liability for the same
one unit of win.

TWO MODES.

  --sensitivity   runnable today, with no captures at all. Re-prices every
                  historical holdout bet at last-traded plus h ticks, for
                  h = 0, 1, 2, ... and reports where the edge rule's return
                  crosses zero. That break-even is the number the captures
                  then have to beat.

  --captures DIR  once real snapshots exist: measures the median tick gap by
                  price band and staleness, and applies THAT to the backtest
                  instead of a swept constant.

Ticks are Betfair ladder increments, so "plus two ticks" means two rungs up
the actual ladder, not a fixed decimal -- which matters because the ladder
coarsens with price and a two-tick move at 6.0 costs five times what it does
at 2.0.
"""
import argparse
import glob
import json
import os
import statistics

import numpy as np
import pandas as pd

COMM = 0.05
PRICE = "p_t0"
SPLIT = pd.Timestamp("2024-07-01")
ODDS_CAP = 8.0
KNOTS = np.log([2.5, 4.0, 6.0])
NM = {"EPL": "Premier League", "ESP": "La Liga",
      "GER": "Bundesliga", "ITA": "Serie A"}
rng = np.random.default_rng(606)

LADDER = [(1.01, 2, .01), (2, 3, .02), (3, 4, .05), (4, 6, .1), (6, 10, .2),
          (10, 20, .5), (20, 30, 1), (30, 50, 2), (50, 100, 5), (100, 1000, 10)]


def tick_index(p):
    n = 0
    for lo, hi, st in LADDER:
        if p >= hi:
            n += round((hi - lo) / st)
        elif p > lo:
            return n + round((p - lo) / st)
        else:
            return n
    return n


_GRID = None


def price_grid():
    global _GRID
    if _GRID is None:
        g = []
        for lo, hi, st in LADDER:
            v = lo
            while v < hi - 1e-9:
                g.append(round(v, 2))
                v += st
        g.append(1000.0)
        _GRID = np.array(g)
    return _GRID


def bump(prices, ticks):
    """Move each price `ticks` rungs UP the ladder (worse for a layer)."""
    g = price_grid()
    idx = np.searchsorted(g, np.asarray(prices) - 1e-9)
    return g[np.clip(idx + int(ticks), 0, len(g) - 1)]


def basis(o):
    x = np.log(np.clip(o, 1.01, None))
    return np.column_stack([np.ones_like(x), x] +
                           [np.clip(x - k, 0, None) for k in KNOTS])


def load_bets():
    """The edge rule's holdout selections, all four leagues."""
    close = json.load(open("report_data_close.json"))
    out = []
    for tag in NM:
        f = f"starters_closing_{tag}.csv"
        if not os.path.exists(f):
            continue
        d = pd.read_csv(f)
        d["mdate"] = pd.to_datetime(d.mdate)
        d = d[(d[PRICE] > 1.01) & (d[PRICE] <= ODDS_CAP)]
        d = d[d.mdate >= SPLIT]
        beta = np.array(close[tag]["sim"]["beta"])
        sel = d[d.xg_share < np.exp(basis(d[PRICE].values) @ beta)].copy()
        sel["lg"] = tag
        out.append(sel)
    S = pd.concat(out).sort_values("mdate")
    S["mk"] = S.lg + "_" + S.match_id.astype(str)
    return S


def roi_at(S, prices):
    r = np.where(S.scored == 1, -(prices - 1), 1.0 * (1 - COMM))
    g = (pd.DataFrame({"r": r, "m": S.mk.values})
         .groupby("m")["r"].agg(["sum", "count"]))
    i = np.arange(len(g))
    b = []
    for _ in range(400):
        k = rng.choice(i, len(i), replace=True)
        c = g["count"].values[k].sum()
        b.append(g["sum"].values[k].sum() / c if c else np.nan)
    return (float(r.mean()), float(np.nanpercentile(b, 2.5)),
            float(np.nanpercentile(b, 97.5)), float(r.sum()))


def sensitivity(S):
    print("=" * 74)
    print("BREAK-EVEN HAIRCUT — how many ticks of slippage the edge absorbs")
    print("=" * 74)
    print(f"  {len(S):,} holdout bets, median price {S[PRICE].median():.2f}\n")
    print(f"  {'ticks':>6}{'med price':>11}{'ROI':>9}{'95% CI':>22}{'profit':>10}")
    prev = None
    cross = None
    for h in range(0, 16):
        p = bump(S[PRICE].values, h)
        m, lo, hi, tot = roi_at(S, p)
        print(f"  {h:>6}{statistics.median(p):>11.2f}{m:>+9.2%}"
              f"{f'[{lo:+.2%}, {hi:+.2%}]':>22}{tot:>+10.0f}u")
        if prev is not None and prev > 0 >= m and cross is None:
            cross = h
        prev = m
    print()
    if cross:
        print(f"  --> the edge rule's return crosses zero at about {cross} ticks.")
    else:
        print("  --> no zero crossing within 15 ticks.")
    print("  The captures now have to show a median gap BELOW that to survive.")
    print("  Note this is the mean return crossing zero; the lower confidence")
    print("  bound crosses earlier, so treat the crossing as optimistic.")
    return cross


def measure(capdir):
    rows = []
    for f in sorted(glob.glob(os.path.join(capdir, "capture_*.jsonl"))):
        for line in open(f):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("_dry_run"):
                continue
            for r in rec.get("runners", []):
                lt = r.get("last_traded")
                atl = r.get("available_to_lay") or []
                if not lt or not atl:
                    continue
                best = atl[0].get("price")
                if not best:
                    continue
                rows.append({"league": rec.get("league"), "last": lt, "lay": best,
                             "ticks": tick_index(best) - tick_index(lt),
                             "size": atl[0].get("size") or 0.0,
                             "mins": rec.get("minutes_to_kickoff")})
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captures", default=None)
    ap.add_argument("--sensitivity", action="store_true")
    a = ap.parse_args()

    S = load_bets()
    cross = sensitivity(S) if (a.sensitivity or not a.captures) else None

    if not a.captures:
        return
    G = measure(os.path.expanduser(a.captures))
    if G.empty:
        print("\nno usable runner snapshots in the capture directory yet")
        return
    print("\n" + "=" * 74)
    print(f"MEASURED ORDER BOOK — {len(G):,} runner snapshots")
    print("=" * 74)
    print(f"  {'price band':<12}{'n':>7}{'med ticks':>11}{'p75':>7}"
          f"{'med lay size':>14}")
    bands = [(1.01, 3), (3, 4.5), (4.5, 6), (6, 8), (8, 1000)]
    hair = {}
    for lo, hi in bands:
        sub = G[(G["last"] >= lo) & (G["last"] < hi)]
        if len(sub) < 5:
            continue
        hair[(lo, hi)] = float(sub.ticks.median())
        print(f"  {f'{lo:g}-{hi:g}':<12}{len(sub):>7,}{sub.ticks.median():>11.1f}"
              f"{sub.ticks.quantile(.75):>7.1f}{sub['size'].median():>14,.0f}")

    # apply the measured, band-specific haircut to every historical bet
    p = S[PRICE].values.copy()
    for i, v in enumerate(p):
        for (lo, hi), t in hair.items():
            if lo <= v < hi:
                p[i] = bump([v], round(t))[0]
                break
    m, lo_, hi_, tot = roi_at(S, p)
    m0, _, _, tot0 = roi_at(S, S[PRICE].values)
    print(f"\n  edge rule at last traded      : {m0:+.2%}  ({tot0:+.0f}u)")
    print(f"  edge rule at the measured lay : {m:+.2%} "
          f"[{lo_:+.2%}, {hi_:+.2%}]  ({tot:+.0f}u)")
    print(f"  cost of execution             : {m0 - m:+.2%}")
    if cross:
        print(f"  measured gap vs {cross}-tick break-even: "
              f"{'SURVIVES' if max(hair.values()) < cross else 'DOES NOT SURVIVE'}")


if __name__ == "__main__":
    main()
