#!/usr/bin/env python3
"""Penalty-taker reassignment: stage 1 (docs/PENALTY_TAKER_PLAN.md).

Penalty attempts only, on the saved development-fold models (no refit of existing components, no simulation).
Current prediction h = the pen_att GLM's point estimate over the start-conditional minutes distribution. Reallocated:

    a_i = c_pen * R_T * f_i * w_i / (w_i + sum_{j != i} p_j w_j),   w = exp(log_fr_pen) ** gamma (GKP 0)

R_T: Poisson GLM of a team's penalty attempts per match (by anyone) on log lamf, log lama, home, fitted per fold on
its training seasons (2016-17..s-1). f_i = E[minutes | start] / 90. p_j: walk-forward P(start) balanced to 11 and
the substitute target (43_goal_conservation.balance). c_pen and gamma walk-forward; 2019-20 is a burn-in (own c_pen), not scored.
Scored: Poisson log-likelihood of tgt_pen_att, outfield starters, 2020-21..2024-25.

Output: data/analysis/penalty_takers/ (rows_<season>.parquet, stage1.json). Report: docs/PENALTY_TAKER_RESULTS.md.
Run: $env:PYTHONUTF8=1; .\\.venv\\Scripts\\python.exe analysis\\42_penalty_takers.py [--recompute]
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parent.parent
AN = ROOT / "data" / "analysis"
OUT = AN / "penalty_takers"
sp = importlib.util.spec_from_file_location("c43", ROOT / "analysis" / "43_goal_conservation.py")
C43 = importlib.util.module_from_spec(sp)
sp.loader.exec_module(C43)
DEV, SCORED, KEY = C43.DEV, C43.SCORED, C43.KEY
GAMMAS = [1.0, 2.0, 3.0, 4.0]
SEED = 42


def season_rows(X13, full, ts):
    M = X13.load_model("dev", ts)
    te = full[(full.season == ts) & full.universe].reset_index(drop=True)
    Fe, _ = X13.eb_features(te, M["kmap"])
    Fx = pd.concat([X13.fixed_features(te, M["pri"]), Fe], axis=1)
    Pm = X13.predict_minutes(M["members"], te, M["mfeats"]).mean(0)
    Xte = pd.concat([te, Fx], axis=1)
    Xte = Xte.loc[:, ~Xte.columns.duplicated()].assign(const=1.0)
    bv = M["bucket_vals"]
    mbar = np.array([0.0] + [bv[k].mean() for k in range(1, X13.K)])
    o = te[["season", "round", "element", "fixture", "was_home", "position", "started", "minutes", "tgt_pen_att",
            "xg_for_pi", "xg_against_pi"]].copy()
    o["h"] = X13.expected_hat(M["fits"]["pen_att"], Xte, Pm, mbar)
    o["s"] = np.exp(Xte["log_fr_pen"].to_numpy(float))
    o.loc[o.position == "GKP", ["h", "s"]] = 0.0
    o["f"] = (Pm * mbar[None, :]).sum(1) / 90.0
    return o


def team_rate_fit(master, ts):
    tr = master[(master.season >= "2016-17") & (master.season < ts)]
    t = tr.groupby(KEY).agg(y=("tgt_pen_att", "sum"), lf=("xg_for_pi", "first"), la=("xg_against_pi", "first")).reset_index()
    X = np.column_stack([np.ones(len(t)), np.log(t.lf), np.log(t.la), t.was_home.astype(float)])
    return sm.GLM(t.y.to_numpy(float), X, family=sm.families.Poisson()).fit().params


def ll(y, mu):
    return y * np.log(np.clip(mu, 1e-12, None)) - mu


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    X13 = C43.load_x13()
    files = [OUT / f"rows_{s}.parquet" for s in DEV]
    if "--recompute" in sys.argv or not all(f.exists() for f in files):
        full = X13.load("2024-25")
        for ts, f in zip(DEV, files):
            season_rows(X13, full, ts).to_parquet(f, index=False)
            print(ts, "rows saved", flush=True)
    R = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    master = pd.read_parquet(AN / "master.parquet", columns=["season", "fixture", "was_home", "started", "minutes",
                                                                 "five_subs", "tgt_pen_att", "xg_for_pi", "xg_against_pi"])
    A = pd.read_parquet(AN / "availability_predictions.parquet",
                        columns=["season", "element", "fixture", "p_none", "p_start", "p_sub"])
    parts, coefs = [], {}
    for ts, d in R.groupby("season"):
        d = d.merge(A, on=["season", "element", "fixture"], how="left")
        d[["p_start", "p_sub"]] = d[["p_start", "p_sub"]].fillna(0.0)
        d["p_none"] = d.p_none.fillna(1.0)
        d["p_bal"] = C43.balance(d, C43.sub_target(master, ts))
        b = team_rate_fit(master, ts)
        coefs[ts] = [float(v) for v in b]
        d["R"] = np.exp(b[0] + b[1] * np.log(d.xg_for_pi) + b[2] * np.log(d.xg_against_pi) + b[3] * d.was_home)
        parts.append(d)
    D = pd.concat(parts, ignore_index=True)
    if "--v2" in sys.argv:
        return main_v2(D)
    for gm in GAMMAS:
        w = D.s ** gm
        tot = (D.p_bal * w).groupby([D[k] for k in KEY]).transform("sum")
        D[f"a0_{gm}"] = D.R * D.f * w / np.maximum(w + tot - D.p_bal * w, 1e-12)
    st = D[(D.started == 1) & (D.position != "GKP")].copy()
    st["ll0"] = ll(st.tgt_pen_att, st.h)
    # walk-forward c_pen per gamma, then per-season log-likelihood gains
    raw = {gm: st.groupby("season")[f"a0_{gm}"].sum() for gm in GAMMAS}
    act = st.groupby("season").tgt_pen_att.sum()
    cpen = {gm: {s: float(act[[p for p in DEV if p < s] or [s]].sum() / raw[gm][[p for p in DEV if p < s] or [s]].sum())
                 for s in DEV} for gm in GAMMAS}
    gain = {s: {} for s in DEV}
    for s, x in st.groupby("season"):
        for gm in GAMMAS:
            gain[s][gm] = float((ll(x.tgt_pen_att, cpen[gm][s] * x[f"a0_{gm}"]) - x.ll0).sum())
    gam = {s: max(GAMMAS, key=lambda g_: sum(gain[p][g_] for p in DEV if p < s)) for s in SCORED}
    x = st[st.season.isin(SCORED)].copy()
    x["mu1"] = 0.0
    for s in SCORED:
        m = x.season == s
        x.loc[m, "mu1"] = cpen[gam[s]][s] * x.loc[m, f"a0_{gam[s]}"]
    x["d"] = ll(x.tgt_pen_att, x.mu1) - x.ll0
    blk = x.groupby(["season", "round"]).d.sum().to_numpy()
    rng = np.random.default_rng(SEED)
    bs = blk[rng.integers(0, len(blk), (5000, len(blk)))].sum(1)
    prim = {"diff": float(blk.sum()), "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
            "rows": int(len(x))}
    folds = {s: float(x.d[x.season == s].sum()) for s in SCORED}

    def ratios(by):
        g = x.groupby(by)
        return pd.DataFrame({"rows": g.size(), "act/pred current": g.tgt_pen_att.sum() / g.h.sum(),
                             "act/pred reallocated": g.tgt_pen_att.sum() / g.mu1.sum()})
    x["lam_q"] = pd.qcut(x.xg_for_pi, 5, labels=False) + 1
    by_pos, by_lam = ratios("position"), ratios("lam_q")
    worse = lambda t: float(((t["act/pred reallocated"] - 1).abs() - (t["act/pred current"] - 1).abs()).max())
    # main-taker subgroups (top h in the team-match, deadline information), starters' summed attempts
    top = D.loc[D.groupby(KEY).h.idxmax(), KEY + ["h", "started"]].rename(columns={"h": "top_h", "started": "top_st"})
    y = x.merge(top, on=KEY)
    sub = {}
    for thr in (0.0, 0.10):
        for ab in (0, 1):
            z = y[(y.top_h >= thr) & (y.top_st == 1 - ab)]
            sub[f"main taker h>={thr}, {'absent' if ab else 'started'}"] = {
                "team-matches": int(z.groupby(KEY).ngroups),
                "act/pred current": float(z.tgt_pen_att.sum() / z.h.sum()),
                "act/pred reallocated": float(z.tgt_pen_att.sum() / z.mu1.sum())}
    go = {"primary CI excludes 0 in favour": prim["ci95"][0] > 0,
          "better in >= 4 of 5 folds": sum(v > 0 for v in folds.values()) >= 4,
          "no position / lambda quintile ratio further from 1 by > 0.03": max(worse(by_pos), worse(by_lam)) <= 0.03}
    res = {"gamma": gam, "c_pen": {s: cpen[gam[s]][s] for s in SCORED}, "team_rate_coefs": coefs, "gain_grid": gain,
           "primary": prim, "folds": folds, "go": go, "go_stage2": all(go.values()),
           "worst_move_pos": worse(by_pos), "worst_move_lam": worse(by_lam), "subgroups": sub}
    json.dump(res, open(OUT / "stage1.json", "w"), indent=1)
    pd.set_option("display.width", 200)
    print(json.dumps({k: res[k] for k in ("gamma", "c_pen", "primary", "folds", "go", "go_stage2")}, indent=1))
    print(by_pos.round(4), by_lam.round(4), pd.DataFrame(sub).T.round(4), sep="\n\n")
    print("\ngamma grid gains by season:\n", pd.DataFrame(gain).round(2))


def deputy_history(D, days=540):
    """Report-only arm (v2 plan): a player's penalty attempts in earlier matches (within `days`, rows with h, i.e.
    development seasons from 2019-20) in which his team's then-main taker (top h in that team-match) did not start."""
    ko = pd.read_parquet(AN / "master.parquet", columns=["season", "element", "fixture", "kickoff_time"])
    d = D.merge(ko, on=["season", "element", "fixture"], how="left")
    top = d.loc[d.groupby(KEY).h.idxmax(), KEY + ["element", "started"]].rename(
        columns={"element": "top_el", "started": "top_st"})
    d = d.merge(top, on=KEY)
    ev = d[(d.top_st == 0) & (d.element != d.top_el) & (d.tgt_pen_att > 0)][["element", "kickoff_time", "tgt_pen_att"]]
    out = np.zeros(len(d))
    evg = {e: g.sort_values("kickoff_time") for e, g in ev.groupby("element")}
    for i, (e, t) in enumerate(zip(d.element.to_numpy(), d.kickoff_time.to_numpy())):
        g = evg.get(e)
        if g is None:
            continue
        kt = g.kickoff_time.to_numpy()
        m = (kt < t) & (kt >= t - np.timedelta64(days, "D"))
        out[i] = g.tgt_pen_att.to_numpy()[m].sum()
    d["dep"] = out
    return d


def main_v2(D):
    D = D.copy()
    D["r"] = np.where(D.f > 0, D.h / np.maximum(D.f, 1e-9), 0.0)
    tot = (D.p_bal * D.r).groupby([D[k] for k in KEY]).transform("sum")
    D["a0"] = D.R * D.f * D.r / np.maximum(D.r + tot - D.p_bal * D.r, 1e-12)
    st = D[(D.started == 1) & (D.position != "GKP")].copy()
    act, raw = st.groupby("season").tgt_pen_att.sum(), st.groupby("season").a0.sum()
    c = {s: float(act[[p for p in DEV if p < s] or [s]].sum() / raw[[p for p in DEV if p < s] or [s]].sum())
         for s in DEV}
    st["mu1"] = st.a0 * st.season.map(c)
    st["d"] = ll(st.tgt_pen_att, st.mu1) - ll(st.tgt_pen_att, st.h)
    x = st[st.season.isin(SCORED)].copy()
    blk = x.groupby(["season", "round"]).d.sum().to_numpy()
    rng = np.random.default_rng(SEED)
    bs = blk[rng.integers(0, len(blk), (5000, len(blk)))].sum(1)
    prim = {"diff": float(blk.sum()), "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
            "rows": int(len(x))}
    folds = {s: float(x.d[x.season == s].sum()) for s in SCORED}

    def ratios(by):
        g = x.groupby(by)
        return pd.DataFrame({"rows": g.size(), "act/pred current": g.tgt_pen_att.sum() / g.h.sum(),
                             "act/pred v2": g.tgt_pen_att.sum() / g.mu1.sum()})
    x["lam_q"] = pd.qcut(x.xg_for_pi, 5, labels=False) + 1
    by_pos, by_lam = ratios("position"), ratios("lam_q")
    worse = lambda t: float(((t["act/pred v2"] - 1).abs() - (t["act/pred current"] - 1).abs()).max())
    top = D.loc[D.groupby(KEY).h.idxmax(), KEY + ["h", "started"]].rename(columns={"h": "top_h", "started": "top_st"})
    y = x.merge(top, on=KEY)
    sub = {}
    for thr in (0.0, 0.10):
        for ab in (0, 1):
            z = y[(y.top_h >= thr) & (y.top_st == 1 - ab)]
            sub[f"main taker h>={thr}, {'absent' if ab else 'started'}"] = {
                "team-matches": int(z.groupby(KEY).ngroups), "act/pred current": float(z.tgt_pen_att.sum() / z.h.sum()),
                "act/pred v2": float(z.tgt_pen_att.sum() / z.mu1.sum())}
    go = {"primary CI excludes 0 in favour": prim["ci95"][0] > 0,
          "better in >= 4 of 5 folds": sum(v > 0 for v in folds.values()) >= 4,
          "no position / lambda quintile ratio further from 1 by > 0.03": max(worse(by_pos), worse(by_lam)) <= 0.03}
    # report-only: who takes the absent taker's penalties
    dd = deputy_history(D)
    dd = dd.merge(st[["season", "element", "fixture", "mu1"]], on=["season", "element", "fixture"], how="left")
    s2 = dd[(dd.started == 1) & (dd.position != "GKP") & (dd.top_st == 0) & dd.season.isin(SCORED)]
    s2 = s2[s2.groupby(KEY).tgt_pen_att.transform("sum") > 0]
    hit = {}
    for name, cols in (("v2 a_i", ["mu1", "h"]), ("deputy history (ties: h)", ["dep", "h"]), ("current h", ["h"])):
        first = s2.sort_values(cols, ascending=False).groupby(KEY).head(1)
        hit[name] = float(first.tgt_pen_att.sum() / s2.tgt_pen_att.sum())
    res = {"c": c, "primary": prim, "folds": folds, "go": go, "go_stage2": all(go.values()),
           "worst_move_pos": worse(by_pos), "worst_move_lam": worse(by_lam), "subgroups": sub,
           "absent_taker_share_to_top_ranked": hit, "absent_taker_team_matches_with_pens": int(s2.groupby(KEY).ngroups)}
    json.dump(res, open(OUT / "stage1_v2.json", "w"), indent=1)
    pd.set_option("display.width", 200)
    print(json.dumps({k: res[k] for k in ("c", "primary", "folds", "go", "go_stage2",
                                          "absent_taker_share_to_top_ranked",
                                          "absent_taker_team_matches_with_pens")}, indent=1))
    print(ratios("position").round(4), by_lam.round(4), pd.DataFrame(sub).T.round(4), sep="\n\n")


if __name__ == "__main__":
    main()
