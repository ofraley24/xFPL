#!/usr/bin/env python3
"""
Pick tau to reduce variance while keeping expected profit high.

WHY THE OBVIOUS COMPARISON IS UNFAIR. At a fixed 1-unit stake per bet, a
looser cutoff both earns more and risks more, so its higher variance is
partly just more money on the table. Comparing variance across tau then
measures position size, not risk efficiency.

THE FAIR COMPARISON fixes CAPITAL. Each gameweek gets the same liability
budget B, split equally by liability across whatever qualifies that week:

    liability per bet = B / n_gw        stake_i = (B / n_gw) / (odds_i - 1)

Gameweek return as a fraction of B is then simply the MEAN return per unit
of liability over that week's bets. Every tau now deploys identical capital,
and the trade-off is real:

    more bets  -> the weekly mean is an average of more draws -> LOWER VARIANCE
    looser cut -> the marginal bets carry less edge          -> LOWER MEAN

So there should be an interior optimum, which is what the fixed-stake
framing could not show.

Constant-liability staking is also what you would actually do: it equalises
the damage a single goal can cause, rather than letting a 3.2 and an 11.0
carry wildly different downside.

Everything is chosen on DISCOVERY and applied once to validation.
"""
import glob
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize

SPLIT = pd.Timestamp("2024-07-01")
COMMISSION = 0.05
KNOTS = np.log([3.0, 5.0, 8.0, 12.0, 20.0])
LO, HI = 3.0, 12.0
rng = np.random.default_rng(9090)


def basis(o):
    x = np.log(np.clip(o, 1.01, None))
    return np.column_stack([np.ones_like(x), x] +
                           [np.clip(x - k, 0, None) for k in KNOTS])


def fit_quantile(X, y, tau):
    def pinball(b):
        r = y - X @ b
        return np.mean(np.maximum(tau * r, (tau - 1) * r))
    b0 = np.zeros(X.shape[1]); b0[0] = np.quantile(y, tau)
    return minimize(pinball, b0, method="Nelder-Mead",
                    options={"maxiter": 40000, "xatol": 1e-9,
                             "fatol": 1e-12}).x


def ret_per_liability(s):
    """Return per unit of LIABILITY: win stake*(1-c) on no goal, lose the
    full liability on a goal. stake = liability / (odds-1)."""
    odds = s.p_t45.values
    win = (1.0 / (odds - 1.0)) * (1 - COMMISSION)     # per unit liability
    return np.where(s.scored.values == 1, -1.0, win)


def weekly(frame, beta):
    f = frame.copy()
    f["cut"] = np.exp(basis(f.p_t45.values) @ beta)
    s = f[(f.xg_share < f.cut) & (f.p_t45 >= LO) & (f.p_t45 < HI)]
    if len(s) < 60:
        return None, None
    r = ret_per_liability(s)
    g = pd.DataFrame({"gw": s.gw.values, "r": r})
    # budget split equally by liability within each gameweek
    w = g.groupby("gw").r.mean()
    return s, w


def summarise(w, s, n_gw):
    dn = w[w < 0]
    return {"bets_per_gw": len(s) / n_gw,
            "mean": w.mean(), "sd": w.std(),
            "sharpe": w.mean() / (w.std() + 1e-12),
            "p_lose": float((w < 0).mean()),
            "p05": float(np.percentile(w, 5)),
            "worst": float(w.min()),
            "downside_sd": float(dn.std()) if len(dn) > 2 else np.nan,
            "sortino": float(w.mean() / (dn.std() + 1e-12)) if len(dn) > 2 else np.nan}


def main():
    d = pd.read_csv("starters_market_bias.csv")
    d["mdate"] = pd.to_datetime(d.mdate)
    sch = pd.concat([pd.read_csv(f) for f in sorted(
        glob.glob("/mnt/user-data/uploads/Downloads/fbref_data/*/schedule.csv"))])
    cw = pd.read_csv("crosswalk/match_id_crosswalk.csv")
    cw = cw[cw.match_id.notna()]; cw["match_id"] = cw.match_id.astype(int)
    gwm = sch[["game_id", "week", "season"]].merge(
        cw[["game_id", "match_id"]], on="game_id")
    d = d.merge(gwm[["match_id", "week", "season"]], on="match_id", how="left")
    d = d[d.week.notna()].copy()
    d["gw"] = (d.season.astype(int).astype(str) + "-W" +
               d.week.astype(int).astype(str).str.zfill(2))
    D, V = d[d.mdate < SPLIT].copy(), d[d.mdate >= SPLIT].copy()
    nD, nV = D.gw.nunique(), V.gw.nunique()
    print(f"discovery {nD} gameweeks | validation {nV} gameweeks")
    print("capital fixed: each gameweek risks the same liability budget,\n"
          "split equally by liability across that week's qualifying bets.\n")

    TAUS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.65, 0.80]
    yD = np.log(np.clip(D.xg_share.values, 1e-9, None))
    XD = basis(D.p_t45.values)
    rows = []
    for tau in TAUS:
        beta = fit_quantile(XD, yD, tau)
        sD, wD = weekly(D, beta)
        if wD is None:
            continue
        sV, wV = weekly(V, beta)
        rows.append({"tau": tau, "beta": beta,
                     "D": summarise(wD, sD, nD),
                     "V": summarise(wV, sV, nV) if wV is not None else None})

    print("=" * 78)
    print("1.  DISCOVERY -- return on a FIXED weekly capital budget")
    print("=" * 78)
    print(f"  {'tau':>6}{'bets/GW':>9}{'mean':>9}{'sd':>8}{'Sharpe':>8}"
          f"{'Sortino':>9}{'P(lose)':>9}{'5th pct':>9}")
    for r in rows:
        x = r["D"]
        print(f"  {r['tau']:>6.2f}{x['bets_per_gw']:>9.1f}{x['mean']:>+9.2%}"
              f"{x['sd']:>8.2%}{x['sharpe']:>8.3f}{x['sortino']:>9.3f}"
              f"{x['p_lose']:>9.1%}{x['p05']:>+9.2%}")

    best = max(rows, key=lambda r: r["D"]["sharpe"])
    print(f"\n  best Sharpe on discovery: tau = {best['tau']:.2f}")
    # efficient frontier reading: cheapest variance per unit of mean given up
    print("\n  the trade-off, relative to the tightest rule:")
    b0 = rows[0]["D"]
    print(f"  {'tau':>6}{'mean vs t=0.05':>16}{'sd vs t=0.05':>15}")
    for r in rows:
        x = r["D"]
        print(f"  {r['tau']:>6.2f}{x['mean']/b0['mean']:>16.2f}x"
              f"{x['sd']/b0['sd']:>14.2f}x")

    print()
    print("=" * 78)
    print("2.  VALIDATION -- curve shown; the CHOICE was made on discovery")
    print("=" * 78)
    print(f"  {'tau':>6}{'bets/GW':>9}{'mean':>9}{'sd':>8}{'Sharpe':>8}"
          f"{'P(lose)':>9}{'5th pct':>9}")
    for r in rows:
        if r["V"] is None:
            continue
        x = r["V"]
        mark = ("  <- best Sharpe on disc." if r["tau"] == best["tau"]
                else ("  <- pre-specified" if r["tau"] == 0.20 else ""))
        print(f"  {r['tau']:>6.2f}{x['bets_per_gw']:>9.1f}{x['mean']:>+9.2%}"
              f"{x['sd']:>8.2%}{x['sharpe']:>8.3f}{x['p_lose']:>9.1%}"
              f"{x['p05']:>+9.2%}{mark}")

    print()
    print("=" * 78)
    print("3.  WHAT IT MEANS OVER A SEASON (38 gameweeks, 100 units at risk)")
    print("=" * 78)
    print(f"  {'tau':>6}{'E[season]':>11}{'sd':>9}{'5th pct':>10}{'95th pct':>10}"
          f"{'P(season<0)':>13}")
    for r in rows:
        if r["V"] is None:
            continue
        beta = r["beta"]
        _, w = weekly(V, beta)
        sims = np.array([rng.choice(w.values, 38, replace=True).sum() * 100
                         for _ in range(6000)])
        print(f"  {r['tau']:>6.2f}{sims.mean():>+11.1f}{sims.std():>9.1f}"
              f"{np.percentile(sims,5):>+10.1f}{np.percentile(sims,95):>+10.1f}"
              f"{(sims<0).mean():>13.1%}")

    print("\n  (each row risks the SAME 100 units per gameweek, so these are")
    print("   directly comparable: more bets is more diversification, not")
    print("   more exposure.)")


if __name__ == "__main__":
    main()
