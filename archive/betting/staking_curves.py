#!/usr/bin/env python3
"""
Validation-set equity curves at tau = 0.30, under three staking schemes.

THE THREE SCHEMES

  a) UNIT STAKE    1 unit staked on every bet. Liability varies with price,
                   so a lay at 11.0 risks 10 units while a lay at 3.2 risks
                   2.2 -- the long prices dominate the downside.
  b) UNIT RISK     constant liability: stake = 1 / (odds - 1). Every bet can
                   lose exactly the same amount. This is the scheme the
                   tau analysis used, and it is what equalises the damage a
                   single goal can do.
  c) KELLY         stake sized on edge and price, compounding on the running
                   bankroll.

KELLY FOR A LAY. Writing f as the fraction of bankroll placed at RISK (the
liability, not the stake), a win returns b = (1-c)/(odds-1) per unit of
liability and a loss costs the whole of it:

    E[log] = (1-q) log(1 + f b) + q log(1 - f)
    f* = (1 - q) - q / b = (1 - q) - q (odds - 1) / (1 - c)

WHERE q COMES FROM, and why it matters. Kelly needs OUR probability, and the
raw model is under-dispersed, so using p_new directly would misstate the
stake. Instead q is the calibrated blend of market price and xG share,
FITTED ON DISCOVERY and applied unchanged here -- the same estimator the
scoring-metrics work validated.

TWO SAFEGUARDS, because textbook Kelly is not deployable as written:
  - bets inside a gameweek settle simultaneously, so sequential Kelly
    overstates the safe size; total liability per gameweek is capped;
  - full Kelly on this edge is violent, so quarter-Kelly is the headline and
    full Kelly is drawn only as a cautionary line.
"""
import glob
import json

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression

SPLIT = pd.Timestamp("2024-07-01")
COMMISSION = 0.05
KNOTS = np.log([3.0, 5.0, 8.0, 12.0, 20.0])
LO, HI, TAU = 3.0, 12.0, 0.30
GW_LIABILITY_CAP = 0.25        # never risk more than 25% of bankroll in a week
OUT = "/home/claude/work/evidence"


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
                    options={"maxiter": 40000, "xatol": 1e-9, "fatol": 1e-12}).x


def lg(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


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

    # cutoff at tau=0.30, fitted on discovery
    beta = fit_quantile(basis(D.p_t45.values),
                        np.log(np.clip(D.xg_share.values, 1e-9, None)), TAU)
    # calibrated probability, fitted on discovery
    mu, sd = D.xg_share.mean(), D.xg_share.std()
    clf = LogisticRegression(max_iter=1000, C=1e6).fit(
        np.column_stack([lg(1 / D.p_t45.values), (D.xg_share.values - mu) / sd]),
        D.scored.values)

    V["cut"] = np.exp(basis(V.p_t45.values) @ beta)
    V["q"] = clf.predict_proba(np.column_stack(
        [lg(1 / V.p_t45.values), (V.xg_share.values - mu) / sd]))[:, 1]
    s = V[(V.xg_share < V.cut) & (V.p_t45 >= LO) & (V.p_t45 < HI)].copy()
    s = s.sort_values(["mdate", "match_id"]).reset_index(drop=True)
    print(f"tau={TAU}: {len(s):,} bets over {s.gw.nunique()} gameweeks, "
          f"{s.mdate.min().date()} .. {s.mdate.max().date()}")
    print(f"  mean odds {s.p_t45.mean():.2f}  realised strike {s.scored.mean():.4f}  "
          f"model q mean {s.q.mean():.4f}  implied {(1/s.p_t45).mean():.4f}")

    odds = s.p_t45.values
    won = (s.scored.values == 0)          # lay wins when he does NOT score
    b = (1 - COMMISSION) / (odds - 1)     # return per unit liability

    # Kelly fraction of bankroll AT RISK, per bet
    f_full = np.clip((1 - s.q.values) - s.q.values / b, 0, 1)
    print(f"  full-Kelly liability fraction: mean {f_full.mean():.3f}, "
          f"median {np.median(f_full):.3f}, max {f_full.max():.3f}")

    # ---------------------------------------------------------------- curves
    # ---- ALL THREE ARE RUN PROPORTIONALLY AND SCALED TO THE SAME MEAN
    # EXPOSURE, so the curves compare ALLOCATION rather than position size.
    # Comparing "1 unit staked" with "1 unit at risk" directly would be
    # meaningless: at a mean price of 6.7 the former risks 5.7x the capital,
    # so it would win on size alone.
    def liab_weights(mode):
        """Relative liability per bet, before scaling."""
        if mode == "stake":
            return (odds - 1) / (odds - 1).mean()   # flat stake -> liability
        if mode == "risk":
            return np.ones(len(s))                  # flat liability
        return f_full / f_full.mean()               # Kelly shape

    def run(mode, target_mean_frac, cap=GW_LIABILITY_CAP):
        w = liab_weights(mode) * target_mean_frac
        bank, path, gw_used = 100.0, np.empty(len(s)), {}
        for i in range(len(s)):
            g = s.gw.iloc[i]
            used = gw_used.get(g, 0.0)
            f = min(w[i], max(cap - used, 0.0))
            gw_used[g] = used + f
            liab = bank * f
            bank += liab * b[i] if won[i] else -liab
            path[i] = bank
        return path

    # quarter Kelly sets the exposure budget everything else matches
    TARGET = float(np.mean(f_full) * 0.25)
    print(f"  common exposure: mean {TARGET:.4f} of bankroll at risk per bet")
    curves = {
        "a) unit stake": run("stake", TARGET),
        "b) unit risk": run("risk", TARGET),
        "c) quarter Kelly": run("kelly", TARGET),
        "full Kelly (cautionary)": run("kelly", float(np.mean(f_full))),
    }

    print()
    print("=" * 76)
    print("RESULTS ON THE VALIDATION SET  (all start at a 100-unit bankroll)")
    print("=" * 76)
    print(f"  {'scheme':<30}{'final':>9}{'return':>9}{'max DD':>9}"
          f"{'longest DD':>12}{'worst bet':>11}")
    rows = []
    for k, c in curves.items():
        peak = np.maximum.accumulate(c)
        dd = (c - peak) / peak
        # longest drawdown in bets
        longest = cur = 0
        for v in dd:
            cur = cur + 1 if v < -1e-12 else 0
            longest = max(longest, cur)
        step = np.diff(np.concatenate([[100.0], c]))
        rows.append({"scheme": k, "final": c[-1], "ret": c[-1] / 100 - 1,
                     "maxdd": dd.min(), "longest": longest,
                     "worst": step.min(),
                     "curve": [round(float(x), 3) for x in c]})
        print(f"  {k:<30}{c[-1]:>9.1f}{c[-1]/100-1:>+9.1%}{dd.min():>9.1%}"
              f"{longest:>12}{step.min():>+11.2f}")

    # per-gameweek stats for the two practical schemes
    print()
    print("  per-gameweek P&L (units, 1-unit schemes):")
    for mode, lab in (("stake", "unit stake"), ("risk", "unit risk")):
        stake = np.ones(len(s)) if mode == "stake" else 1.0 / (odds - 1)
        pnl = np.where(won, stake * (1 - COMMISSION), -stake * (odds - 1))
        per = pd.Series(pnl).groupby(s.gw.values).sum()
        print(f"    {lab:<12} mean {per.mean():+.2f}  sd {per.std():.2f}  "
              f"worst {per.min():+.2f}  losing weeks {(per < 0).mean():.1%}")

    json.dump({"bets": len(s), "gameweeks": int(s.gw.nunique()),
               "dates": [str(s.mdate.min().date()), str(s.mdate.max().date())],
               "mean_odds": float(s.p_t45.mean()),
               "strike": float(s.scored.mean()),
               "kelly_mean_f": float(f_full.mean()),
               "x": [str(x.date()) for x in s.mdate],
               "gw": list(s.gw.values),
               "curves": rows}, open(f"{OUT}/staking.json", "w"))
    print(f"\nsaved -> {OUT}/staking.json")


if __name__ == "__main__":
    main()
