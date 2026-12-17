#!/usr/bin/env python3
"""Soft conservation of player goals against the team total: stage 1 (docs/CONSERVATION_PLAN.md).

Goals only, on the saved development-fold models (no refit, no simulation). For every universe player-fixture of a
development season, g = the calibrated open-play expected goals GIVEN A START: the goal_open GLM's point estimate
over the start-conditional minutes distribution (13's expected_hat), mapped through the fold's walk-forward spline
calibration at its point coefficients. Then, per team-match T and focal starter i,

    S_T,i = g_i + sum_{j != i} p_j g_j,   k_T,i = clip((c * lambda_T / S_T,i) ** eps, 0.5, 2)

with p_j the walk-forward P(start) (availability_predictions.parquet) balanced to 11 per team-match and the
substitute target, c the walk-forward ratio of actual starters' summed g to lambda, eps chosen walk-forward on a grid.
Scored: Poisson log-likelihood of open-play goals (tgt_np_goals) of starters, 2020-21..2024-25.

Clarifications fixed before the first scored run (also in docs/CONSERVATION_RESULTS.md):
  * g is recomputed from the saved fold models (the saved predictions hold goals including penalties only); the
    current model's prediction in the comparison is this same g, so both arms share it.
  * 2019-20 (burn-in, not scored) has no earlier out-of-sample season for c: its own ratio is used there, only for
    choosing eps for later folds.
  * Substitute target for balancing: mean substitute appearances per team-match in earlier seasons of the same
    five-substitute era, else of all earlier seasons (as in 26_forecast.sub_target, with that fallback).

Output: data/analysis/conservation/ (g_<season>.parquet, stage1.json). Report: docs/CONSERVATION_RESULTS.md.
Run: $env:PYTHONUTF8=1; .\\.venv\\Scripts\\python.exe analysis\\41_goal_conservation.py [--recompute-g]
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import brentq

ROOT = Path(__file__).resolve().parent.parent
AN = ROOT / "data" / "analysis"
OUT = AN / "conservation"
DOCS = ROOT / "docs"
DEV = ["2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25"]
SCORED = DEV[1:]
GRID = np.round(np.arange(0, 1.0001, 0.1), 1)
KEY = ["season", "fixture", "was_home"]
SEED = 41


def load_x13():
    sp = importlib.util.spec_from_file_location("x13", ROOT / "analysis" / "13_xp_model.py")
    m = importlib.util.module_from_spec(sp)
    saved = sys.argv
    sys.argv = sys.argv[:1]
    sp.loader.exec_module(m)
    sys.argv = saved
    return m


def compute_g(X13, full, ts):
    """Calibrated open-play expected goals given a start for every universe row of season ts."""
    M = X13.load_model("dev", ts)
    te = full[(full.season == ts) & full.universe].reset_index(drop=True)
    Fte_eb, _ = X13.eb_features(te, M["kmap"])
    Fte = pd.concat([X13.fixed_features(te, M["pri"]), Fte_eb], axis=1)
    Pm = X13.predict_minutes(M["members"], te, M["mfeats"]).mean(0)
    Xte = pd.concat([te, Fte], axis=1)
    Xte = Xte.loc[:, ~Xte.columns.duplicated()].assign(const=1.0)
    bv = M["bucket_vals"]
    mbar = np.array([0.0] + [bv[k].mean() for k in range(1, X13.K)])
    ehat = X13.expected_hat(M["fits"]["goal_open"], Xte, Pm, mbar)
    if M["cal"] is None:                                  # first fold (2019-20): no earlier pool, uncalibrated as in 13
        g = ehat.copy()
    else:
        cal = M["cal"]["goal_open"]
        g = np.exp(X13.calibration_basis(cal, ehat) @ cal["params"])
    g[(te.position == "GKP").to_numpy()] = 0.0          # goal_open excludes goalkeepers
    out = te[["season", "round", "element", "fixture", "was_home", "position", "started", "minutes",
              "tgt_np_goals", "xg_for_pi", "five_subs"]].copy()
    out["ehat"], out["g"] = ehat, g
    return out


def sub_target(master, ts):
    era = master[master.season == ts].five_subs.mode().iloc[0]
    m = master[(master.season < ts) & (master.five_subs == era)]
    if not len(m):
        m = master[master.season < ts]
    s = (m.started == 0) & (m.minutes > 0)
    return float(s.groupby([m.season, m.fixture, m.was_home]).sum().mean())


def balance(d, n_sub, starters=11):
    """26_forecast.balance for every team-match: one log-odds shift of start:none and one of sub:none."""
    ps, pb, pn = d.p_start.to_numpy().copy(), d.p_sub.to_numpy().copy(), d.p_none.to_numpy().copy()
    for _, idx in d.groupby(["fixture", "was_home"]).indices.items():
        live = idx[(ps[idx] + pb[idx]) > 0]
        if len(live) <= starters:
            continue
        s0, b0, n0 = ps[live], pb[live], pn[live]

        def mix(c, b):
            es, eb = s0 * np.exp(c), b0 * np.exp(b)
            z = n0 + es + eb
            return es / z, eb / z
        c = b = 0.0
        try:
            for _ in range(100):
                c = brentq(lambda x: mix(x, b)[0].sum() - starters, -60, 60)
                b = brentq(lambda x: mix(c, x)[1].sum() - n_sub, -60, 60)
                s_, b_ = mix(c, b)
                if abs(s_.sum() - starters) < 1e-9 and abs(b_.sum() - n_sub) < 1e-9:
                    break
            ps[live], pb[live] = mix(c, b)
        except ValueError:
            pass                                          # left unbalanced (counted in the report)
    return ps


def table(g_all, A, master):
    parts = []
    for ts, d in g_all.groupby("season"):
        d = d.merge(A, on=["season", "element", "fixture"], how="left")
        d[["p_start", "p_sub"]] = d[["p_start", "p_sub"]].fillna(0.0)
        d["p_none"] = d.p_none.fillna(1.0)
        d["p_bal"] = balance(d, sub_target(master, ts))
        parts.append(d)
    D = pd.concat(parts, ignore_index=True)
    D["pg"] = D.p_bal * D.g
    tot = D.groupby(KEY).pg.transform("sum")
    D["S"] = D.g + tot - D.pg                             # focal counted as starting
    return D


def c_by_season(D):
    st = D[D.started == 1]
    num = st.groupby("season").g.sum()
    lam = D.drop_duplicates(KEY).groupby("season").xg_for_pi.sum()
    c = {}
    for ts in DEV:
        prev = [s for s in DEV if s < ts]
        use = prev if prev else [ts]                      # 2019-20 burn-in only (see header)
        c[ts] = float(num[use].sum() / lam[use].sum())
    return c


def k_factor(x, c, eps):
    return np.clip((c * x.xg_for_pi / x.S) ** eps, 0.5, 2.0)


def ll(y, mu):
    return y * np.log(np.clip(mu, 1e-12, None)) - mu


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    X13 = load_x13()
    gfiles = [OUT / f"g_{s}.parquet" for s in DEV]
    if "--recompute-g" in sys.argv or not all(f.exists() for f in gfiles):
        full = X13.load("2024-25")
        for ts, f in zip(DEV, gfiles):
            gs = compute_g(X13, full, ts)
            gs.to_parquet(f, index=False)
            print(f"{ts}: {len(gs):,} rows; starters' mean g {gs.g[gs.started == 1].mean():.4f} "
                  f"vs actual open-play goals {gs.tgt_np_goals[gs.started == 1].mean():.4f}", flush=True)
    g_all = pd.concat([pd.read_parquet(f) for f in gfiles], ignore_index=True)
    A = pd.read_parquet(AN / "availability_predictions.parquet",
                        columns=["season", "element", "fixture", "p_none", "p_start", "p_sub"])
    master = pd.read_parquet(AN / "master.parquet", columns=["season", "fixture", "was_home", "started", "minutes",
                                                                 "five_subs"])
    D = table(g_all, A, master)
    c = c_by_season(D)
    st = D[(D.started == 1) & (D.position != "GKP") & D.tgt_np_goals.notna()].copy()
    st["ll0"] = ll(st.tgt_np_goals, st.g)
    # eps grid: per-season log-likelihood gain over the current model
    gain = {s: {} for s in DEV}
    for s, x in st.groupby("season"):
        for e in GRID:
            gain[s][float(e)] = float((ll(x.tgt_np_goals, x.g * k_factor(x, c[s], e)) - x.ll0).sum())
    eps = {s: max(GRID, key=lambda e: sum(gain[p][float(e)] for p in DEV if p < s)) for s in SCORED}
    eps = {s: float(v) for s, v in eps.items()}
    x = st[st.season.isin(SCORED)].copy()
    x["k"] = [0.0] * len(x)
    for s in SCORED:
        m = x.season == s
        x.loc[m, "k"] = k_factor(x[m], c[s], eps[s])
    x["mu1"] = x.g * x.k
    x["d"] = ll(x.tgt_np_goals, x.mu1) - x.ll0
    # block bootstrap over (season, gameweek)
    blk = x.groupby(["season", "round"]).d.sum().to_numpy()
    rng = np.random.default_rng(SEED)
    bs = blk[rng.integers(0, len(blk), (5000, len(blk)))].sum(1)
    prim = {"diff": float(blk.sum()), "ci95": [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
            "per_row": float(x.d.mean()), "rows": int(len(x))}
    folds = {s: float(x.d[x.season == s].sum()) for s in SCORED}

    def ratios(by):
        g = x.groupby(by)
        return pd.DataFrame({"rows": g.size(), "act/pred current": g.tgt_np_goals.sum() / g.g.sum(),
                             "act/pred conserved": g.tgt_np_goals.sum() / g.mu1.sum()})
    lamq = pd.qcut(x.xg_for_pi, 5)
    x["lam_q"] = lamq.cat.codes + 1
    x["p_dec"] = pd.qcut(x.p_bal.rank(method="first"), 10, labels=False) + 1
    by_pos, by_lam, by_p = ratios("position"), ratios("lam_q"), ratios("p_dec")
    worse = lambda t: float(((t["act/pred conserved"] - 1).abs() - (t["act/pred current"] - 1).abs()).max())
    # star-absent subgroup: top g in the team-match (deadline information), absent; other MID/FWD starters
    top = D.loc[D.groupby(KEY).g.idxmax(), KEY + ["element", "g", "started"]].rename(
        columns={"element": "top_el", "g": "top_g", "started": "top_started"})
    y = x.merge(top, on=KEY)
    y = y[(y.element != y.top_el) & y.position.isin(["MID", "FWD"])]
    star = {}
    for thr in (0.30, 0.45):
        for ab in (0, 1):
            z = y[(y.top_g >= thr) & (y.top_started == 1 - ab)]
            star[f"top g>={thr}, {'absent' if ab else 'started'}"] = {
                "team-matches": int(z.groupby(KEY).ngroups), "act/pred current": float(z.tgt_np_goals.sum() / z.g.sum()),
                "act/pred conserved": float(z.tgt_np_goals.sum() / z.mu1.sum())}
    go = {"primary CI excludes 0 in favour": prim["ci95"][0] > 0,
          "better in >= 4 of 5 folds": sum(v > 0 for v in folds.values()) >= 4,
          "no position / lambda quintile ratio further from 1 by > 0.01": max(worse(by_pos), worse(by_lam)) <= 0.01}
    res = {"c": c, "eps": eps, "gain_grid": gain, "primary": prim, "folds": folds, "go": go,
           "go_stage2": all(go.values()), "worst_move_pos": worse(by_pos), "worst_move_lam": worse(by_lam),
           "star": star, "k_summary": x.k.describe().to_dict()}
    json.dump(res, open(OUT / "stage1.json", "w"), indent=1)
    pd.set_option("display.width", 200)
    print(json.dumps({k: res[k] for k in ("c", "eps", "primary", "folds", "go", "go_stage2")}, indent=1))
    print(by_pos.round(4), by_lam.round(4), by_p.round(4), pd.DataFrame(star).T.round(4), sep="\n\n")
    print("\nk:", x.k.describe().round(3).to_dict())
    print("\neps grid gains by season:\n", pd.DataFrame(gain).round(2))


if __name__ == "__main__":
    main()
