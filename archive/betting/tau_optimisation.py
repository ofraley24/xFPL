#!/usr/bin/env python3
"""
Choose the quantile tau to maximise expected profit, not ROI.

THE TRADE-OFF. A tighter cutoff (low tau) bets only the most mispriced
starters: high ROI per bet, few bets. A looser cutoff takes more marginal
ones: lower ROI, more bets. ROI alone picks the tightest rule and ignores
that it barely trades; profit per gameweek is the quantity that actually
matters.

BUT "PROFIT PER GAMEWEEK" IS AMBIGUOUS, and the two readings disagree.

  FIXED UNIT STAKE   one unit on every qualifying bet. Profit per gameweek
                     is bets x ROI, so as long as ROI stays positive, MORE
                     BETS ALWAYS WINS and the objective pushes tau to 1.0.
                     The capital required grows with it, unbudgeted.
  FIXED LIABILITY    a budget of L units at risk per gameweek, split across
                     whatever qualifies. Profit is then L x (profit per unit
                     of liability), so the objective becomes return on
                     CAPITAL, and adding weak bets genuinely hurts.

The second is the real constraint -- at a mean lay price near 7 the binding
resource is liability, not notional stake -- so it is the primary objective
here, with the first reported alongside to show how differently they rank.

PROTOCOL. tau=0.20 was pre-specified so that it could not be tuned on the
validation set, and that discipline is kept: the objective is maximised on
DISCOVERY only, and the chosen tau is then applied once to validation. The
full validation curve is printed too, but picking from it would be exactly
the error Addendum 2 was written about.
"""
import glob
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize

SPLIT = pd.Timestamp("2024-07-01")
COMMISSION = 0.05
KNOTS = np.log([3.0, 5.0, 8.0, 12.0, 20.0])
rng = np.random.default_rng(808)
LO, HI = 3.0, 12.0          # odds window held fixed at the established rule


def basis(odds):
    x = np.log(np.clip(odds, 1.01, None))
    return np.column_stack([np.ones_like(x), x] +
                           [np.clip(x - k, 0, None) for k in KNOTS])


def fit_quantile(X, y, tau):
    def pinball(b):
        r = y - X @ b
        return np.mean(np.maximum(tau * r, (tau - 1) * r))
    b0 = np.zeros(X.shape[1]); b0[0] = np.quantile(y, tau)
    return minimize(pinball, b0, method="Nelder-Mead",
                    options={"maxiter": 40000, "xatol": 1e-9, "fatol": 1e-12}).x


def lay(s):
    return np.where(s.scored == 1, -(s.p_t45 - 1), 1.0 * (1 - COMMISSION))


def load():
    d = pd.read_csv("starters_market_bias.csv")
    d["mdate"] = pd.to_datetime(d.mdate)
    sch = pd.concat([pd.read_csv(f) for f in sorted(
        glob.glob("/mnt/user-data/uploads/Downloads/fbref_data/*/schedule.csv"))])
    cw = pd.read_csv("crosswalk/match_id_crosswalk.csv")
    cw = cw[cw.match_id.notna()]; cw["match_id"] = cw.match_id.astype(int)
    gw = sch[["game_id", "week", "season"]].merge(
        cw[["game_id", "match_id"]], on="game_id")
    d = d.merge(gw[["match_id", "week", "season"]], on="match_id", how="left")
    d = d[d.week.notna()].copy()
    d["gw"] = (d.season.astype(int).astype(str) + "-W" +
               d.week.astype(int).astype(str).str.zfill(2))
    return d


def evaluate(frame, beta, n_gw):
    """Per-gameweek economics for one fitted cutoff."""
    f = frame.copy()
    f["cut"] = np.exp(basis(f.p_t45.values) @ beta)
    s = f[(f.xg_share < f.cut) & (f.p_t45 >= LO) & (f.p_t45 < HI)]
    if len(s) < 60:
        return None
    r = lay(s)
    liab = (s.p_t45 - 1).values
    g = pd.DataFrame({"gw": s.gw.values, "pnl": r, "liab": liab})
    per = g.groupby("gw").agg(pnl=("pnl", "sum"), liab=("liab", "sum"),
                              n=("pnl", "size"))
    return {
        "n": len(s), "bets_per_gw": len(s) / n_gw,
        "roi": r.mean(), "roi_liab": r.sum() / liab.sum(),
        # fixed unit stake: profit per gameweek
        "profit_unit": r.sum() / n_gw,
        # fixed liability budget of 100 units per gameweek
        "profit_budget": 100.0 * (r.sum() / liab.sum()),
        "liab_per_gw": liab.sum() / n_gw,
        "gw_sd": per.pnl.std(),
        "sharpe": per.pnl.mean() / (per.pnl.std() + 1e-9),
        "p_lose_gw": float((per.pnl < 0).mean()),
    }


def main():
    d = load()
    D, V = d[d.mdate < SPLIT].copy(), d[d.mdate >= SPLIT].copy()
    nD, nV = D.gw.nunique(), V.gw.nunique()
    print(f"discovery {len(D):,} rows / {nD} gameweeks | "
          f"validation {len(V):,} rows / {nV} gameweeks")

    TAUS = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50, 0.65, 0.80, 1.00]
    yD = np.log(np.clip(D.xg_share.values, 1e-9, None))
    XD = basis(D.p_t45.values)

    rows = []
    for tau in TAUS:
        beta = fit_quantile(XD, yD, tau) if tau < 1.0 else None
        if tau >= 1.0:
            beta = np.array([np.log(1e9)] + [0] * (XD.shape[1] - 1))  # take all
        rd = evaluate(D, beta, nD)
        rv = evaluate(V, beta, nV)
        if rd is None:
            continue
        rows.append({"tau": tau, "beta": beta, "D": rd, "V": rv})

    print()
    print("=" * 78)
    print("1.  DISCOVERY -- the two objectives rank tau differently")
    print("=" * 78)
    print(f"  {'tau':>6}{'bets/GW':>9}{'ROI':>9}{'ROI/liab':>10}"
          f"{'profit/GW':>11}{'profit/GW':>11}{'liab/GW':>9}")
    print(f"  {'':>6}{'':>9}{'':>9}{'':>10}{'(1u stake)':>11}{'(100u cap)':>11}{'':>9}")
    for r in rows:
        x = r["D"]
        print(f"  {r['tau']:>6.2f}{x['bets_per_gw']:>9.1f}{x['roi']:>+9.2%}"
              f"{x['roi_liab']:>+10.2%}{x['profit_unit']:>+11.2f}"
              f"{x['profit_budget']:>+11.2f}{x['liab_per_gw']:>9.1f}")

    best_unit = max(rows, key=lambda r: r["D"]["profit_unit"])
    best_cap = max(rows, key=lambda r: r["D"]["profit_liab"]
                   if "profit_liab" in r["D"] else r["D"]["profit_budget"])
    print(f"\n  maximising profit/GW at FIXED UNIT STAKE -> tau = {best_unit['tau']:.2f}")
    print(f"  maximising profit/GW at FIXED CAPITAL     -> tau = {best_cap['tau']:.2f}")
    print("  (the first keeps rising with tau because more bets at positive ROI")
    print("   always adds profit when capital is ignored; the second does not)")

    print()
    print("=" * 78)
    print("2.  RISK PER GAMEWEEK, ON DISCOVERY")
    print("=" * 78)
    print(f"  {'tau':>6}{'profit/GW':>11}{'GW sd':>9}{'Sharpe':>9}{'P(losing GW)':>14}")
    for r in rows:
        x = r["D"]
        print(f"  {r['tau']:>6.2f}{x['profit_unit']:>+11.2f}{x['gw_sd']:>9.2f}"
              f"{x['sharpe']:>9.3f}{x['p_lose_gw']:>14.1%}")

    print()
    print("=" * 78)
    print("3.  VALIDATION -- full curve shown, but the CHOICE was made above")
    print("=" * 78)
    print(f"  {'tau':>6}{'bets/GW':>9}{'ROI':>9}{'ROI/liab':>10}"
          f"{'profit/GW':>11}{'profit/GW':>11}")
    print(f"  {'':>6}{'':>9}{'':>9}{'':>10}{'(1u stake)':>11}{'(100u cap)':>11}")
    for r in rows:
        if r["V"] is None:
            continue
        x = r["V"]
        mark = ""
        if r["tau"] == best_cap["tau"]:
            mark = "  <- chosen on capital"
        elif r["tau"] == 0.20:
            mark = "  <- pre-specified"
        print(f"  {r['tau']:>6.2f}{x['bets_per_gw']:>9.1f}{x['roi']:>+9.2%}"
              f"{x['roi_liab']:>+10.2%}{x['profit_unit']:>+11.2f}"
              f"{x['profit_budget']:>+11.2f}{mark}")

    # honest comparison of the two candidate rules on validation
    print()
    print("=" * 78)
    print("4.  HEAD TO HEAD ON VALIDATION")
    print("=" * 78)
    for lab, r in (("pre-specified tau = 0.20",
                    next(x for x in rows if x["tau"] == 0.20)),
                   (f"capital-optimal tau = {best_cap['tau']:.2f} (chosen on discovery)",
                    best_cap)):
        x = r["V"]
        f = V.copy()
        f["cut"] = np.exp(basis(f.p_t45.values) @ r["beta"])
        s = f[(f.xg_share < f.cut) & (f.p_t45 >= LO) & (f.p_t45 < HI)]
        ret = lay(s)
        per = pd.DataFrame({"gw": s.gw.values, "pnl": ret}).groupby("gw").pnl.sum()
        uniq = per.index.values
        sims = [rng.choice(per.values, len(uniq), replace=True).sum()
                for _ in range(2000)]
        print(f"\n  {lab}")
        print(f"    bets {len(s):,} ({x['bets_per_gw']:.1f}/GW)   "
              f"ROI {x['roi']:+.2%}   ROI/liab {x['roi_liab']:+.2%}")
        print(f"    profit/GW at 1u stake  {x['profit_unit']:+.2f} units")
        print(f"    profit/GW at 100u cap  {x['profit_budget']:+.2f} units")
        print(f"    losing gameweeks {x['p_lose_gw']:.1%}   "
              f"season P&L 5th-95th pct [{np.percentile(sims,5):+.0f}, "
              f"{np.percentile(sims,95):+.0f}] units")


if __name__ == "__main__":
    main()
