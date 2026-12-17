#!/usr/bin/env python3
"""Research experiment: team expected goals implied by bookmaker odds vs the pi-rating fixture expectations.

Question: do market-implied team goal means predict Premier League goals better than xg_for_pi / xg_against_pi,
and does a log-space blend help? Report: docs/ODDS_TEAM_XG.md. Nothing here feeds the live pipeline.

Inputs (read only):
  data/external/odds/football-data/E0_<yyyy>.csv   football-data.co.uk EPL files (see MANIFEST.sha256 there)
  data/ratings_eval/fpl_team_fixture_ratings.csv   pi ratings, played fixtures rated as of their GW deadline
  data/crosswalk/team_crosswalk.csv                FPL team id -> Understat team name per season
  data/interim/pre2019/fitted_params_pre2019.json  rho (Dixon-Coles), same parameter set as the ratings
Outputs: data/analysis/odds_team_xg/{matches.csv, results.json}

Odds: market average ("BbAv*" to 2018-19, "Avg*" from 2019-20) 1X2 and over/under 2.5, the prices
football-data collects on Friday afternoon for weekend games (Tuesday for midweek). Closing averages ("AvgC*")
exist from 2019-20 and serve only as an upper bound. Margin is removed proportionally within each market.
For each match (lam_h, lam_a) minimise the cross-entropy between the de-margined probabilities
(H, D, A, Over, Under) and those of a Dixon-Coles score grid with the fixed rho.

Splits (PROTOCOL.md section 5): 2025-26 is the sealed holdout and is dropped on load: not scored, not used for
tuning. The blend weight for test season S is the w in [0,1] maximising Poisson log-likelihood on all
development seasons before S (2016-17 .. S-1, never 2025-26). Test seasons: 2017-18 .. 2024-25 and 2026-27.
Run: PYTHONUTF8=1 .venv/Scripts/python.exe analysis/39_odds_team_xg.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

ROOT = Path(__file__).resolve().parent.parent
ODDS = ROOT / "data/external/odds/football-data"
OUT = ROOT / "data/analysis/odds_team_xg"
HOLDOUT = "2025-26"
SEASONS = ["2016-17", "2017-18", "2018-19", "2019-20", "2020-21", "2021-22", "2022-23", "2023-24",
           "2024-25", "2025-26", "2026-27"]
NAME = {"Man City": "Manchester City", "Man United": "Manchester United", "Newcastle": "Newcastle United",
        "Nott'm Forest": "Nottingham Forest", "West Brom": "West Bromwich Albion",
        "Wolves": "Wolverhampton Wanderers"}
GMAX = 11
G = np.arange(GMAX)
RNG = np.random.default_rng(20261217)


def dc_grid(lh, la, rho):
    """Dixon-Coles score matrix P[x, y] (home x, away y), renormalised over 0..GMAX-1."""
    ph = np.exp(G * np.log(lh) - lh - gammaln(G + 1))
    pa = np.exp(G * np.log(la) - la - gammaln(G + 1))
    m = np.outer(ph, pa)
    m[0, 0] *= 1 - lh * la * rho
    m[0, 1] *= 1 + lh * rho
    m[1, 0] *= 1 + la * rho
    m[1, 1] *= 1 - rho
    return m / m.sum()


TOT = G[:, None] + G[None, :]


def grid_probs(m):
    return np.array([np.tril(m, -1).sum(), np.trace(m), np.triu(m, 1).sum(),
                     m[TOT > 2.5].sum(), m[TOT < 2.5].sum()])


def implied_lambdas(p, rho, x0):
    """p = de-margined (H, D, A, Over, Under). Cross-entropy fit of log(lam_h), log(lam_a)."""
    def f(z):
        q = grid_probs(dc_grid(np.exp(z[0]), np.exp(z[1]), rho))
        return -(p * np.log(np.clip(q, 1e-12, None))).sum()
    r = minimize(f, np.log(x0), method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-10, "maxiter": 400})
    lh, la = np.exp(r.x)
    q = grid_probs(dc_grid(lh, la, rho))
    return lh, la, float(np.abs(q - p).max())


def demargin(o):
    inv = 1.0 / o
    return inv / inv.sum()


def load_odds(season):
    code = season[2:4] + season[5:7]
    d = pd.read_csv(ODDS / f"E0_{code}.csv", encoding="utf-8-sig").dropna(subset=["HomeTeam"])
    pre = ("BbAvH", "BbAvD", "BbAvA", "BbAv>2.5", "BbAv<2.5") if "BbAvH" in d else \
          ("AvgH", "AvgD", "AvgA", "Avg>2.5", "Avg<2.5")
    clo = ("AvgCH", "AvgCD", "AvgCA", "AvgC>2.5", "AvgC<2.5")
    rows = []
    for _, r in d.iterrows():
        row = {"season": season, "home": NAME.get(r.HomeTeam, r.HomeTeam), "away": NAME.get(r.AwayTeam, r.AwayTeam),
               "date": r.Date, "hg": r.FTHG, "ag": r.FTAG}
        for tag, cols in (("pre", pre), ("close", clo)):
            if all(c in d for c in cols) and r[list(cols)].notna().all():
                p = np.r_[demargin(r[list(cols[:3])].astype(float).values),
                          demargin(r[list(cols[3:])].astype(float).values)]
                row.update({f"{tag}_{k}": v for k, v in zip(["pH", "pD", "pA", "pO", "pU"], p)})
        rows.append(row)
    return pd.DataFrame(rows)


def build(rho):
    rat = pd.read_csv(ROOT / "data/ratings_eval/fpl_team_fixture_ratings.csv")
    rat = rat[(rat.season != HOLDOUT) & rat.was_home & ~rat.is_prediction]
    cw = pd.read_csv(ROOT / "data/crosswalk/team_crosswalk.csv")[["season", "fpl_team_id", "us_team"]]
    rat = rat.merge(cw.rename(columns={"fpl_team_id": "fpl_team_id", "us_team": "home"}), on=["season", "fpl_team_id"]) \
             .merge(cw.rename(columns={"fpl_team_id": "fpl_opp_id", "us_team": "away"}), on=["season", "fpl_opp_id"])
    rat = rat[["season", "event", "kickoff_time", "home", "away", "xg_for_pi", "xg_against_pi"]] \
        .rename(columns={"xg_for_pi": "pi_h", "xg_against_pi": "pi_a"})
    odds = pd.concat([load_odds(s) for s in SEASONS if s != HOLDOUT], ignore_index=True)
    m = rat.merge(odds, on=["season", "home", "away"], how="inner", validate="one_to_one")
    lost = len(rat) - len(m)
    for tag in ("pre", "close"):
        out = []
        for _, r in m.iterrows():
            if pd.isna(r.get(f"{tag}_pH")):
                out.append((np.nan, np.nan, np.nan))
                continue
            p = r[[f"{tag}_{k}" for k in ["pH", "pD", "pA", "pO", "pU"]]].values.astype(float)
            out.append(implied_lambdas(p, rho, (r.pi_h, r.pi_a)))
        m[[f"{tag}_h", f"{tag}_a", f"{tag}_fiterr"]] = np.array(out)
    return m, lost


def team_rows(m, src):
    """One row per team-fixture: lam for goals scored, lam_opp for goals conceded, goals, event."""
    a = pd.DataFrame({"season": m.season, "event": m.event, "lam": m[f"{src}_h"], "lam_opp": m[f"{src}_a"],
                      "g": m.hg, "ga": m.ag})
    b = pd.DataFrame({"season": m.season, "event": m.event, "lam": m[f"{src}_a"], "lam_opp": m[f"{src}_h"],
                      "g": m.ag, "ga": m.hg})
    return pd.concat([a, b], ignore_index=True)


def pois_ll(g, lam):
    return g * np.log(lam) - lam - gammaln(g + 1)


def cs_prob(lh, la, rho):
    """P(home keeps clean sheet) = P(away 0), P(away clean sheet) = P(home 0), Dixon-Coles."""
    ph = np.array([dc_grid(x, y, rho)[:, 0].sum() for x, y in zip(lh, la)])
    pa = np.array([dc_grid(x, y, rho)[0, :].sum() for x, y in zip(lh, la)])
    return ph, pa


def blend(m, w, a="pre", b="pi"):
    return (np.exp(w * np.log(m[f"{a}_h"]) + (1 - w) * np.log(m[f"{b}_h"])),
            np.exp(w * np.log(m[f"{a}_a"]) + (1 - w) * np.log(m[f"{b}_a"])))


def best_w(train, a="pre"):
    ws = np.linspace(0, 1, 101)
    ll = [pois_ll(np.r_[train.hg, train.ag], np.r_[blend(train, w, a)]).sum() for w in ws]
    return float(ws[int(np.argmax(ll))])


def metrics(sub, rho, src_h, src_a):
    g = np.r_[sub.hg, sub.ag]
    lam = np.r_[src_h, src_a]
    cs_h, cs_a = cs_prob(np.asarray(src_h), np.asarray(src_a), rho)
    cs_p = np.r_[cs_h, cs_a]
    cs_y = np.r_[sub.ag == 0, sub.hg == 0].astype(float)
    return {"ll": pois_ll(g, lam), "se": (g - lam) ** 2, "brier": (cs_p - cs_y) ** 2, "cs_p": cs_p, "cs_y": cs_y,
            "ll_cs": cs_y * np.log(cs_p) + (1 - cs_y) * np.log(1 - cs_p)}


def boot_diff(d, ev, n=2000):
    """Block bootstrap of mean(d) resampling (season, gameweek) blocks: 95% CI."""
    keys = pd.Series(ev).astype("category").cat.codes.values
    k = keys.max() + 1
    s = np.bincount(keys, weights=d, minlength=k)
    c = np.bincount(keys, minlength=k)
    idx = RNG.integers(0, k, size=(n, k))
    means = s[idx].sum(1) / c[idx].sum(1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def main():
    rho = json.load(open(ROOT / "data/interim/pre2019/fitted_params_pre2019.json"))["rho"]
    OUT.mkdir(parents=True, exist_ok=True)
    m, lost = build(rho)
    m.to_csv(OUT / "matches.csv", index=False)
    dev = [s for s in SEASONS if s != HOLDOUT]
    tests = dev[1:]
    res = {"rho": rho, "n_matches": int(len(m)), "unmatched_rating_rows": int(lost),
           "fit_err_max_pre": float(m.pre_fiterr.max()), "fit_err_p99_pre": float(m.pre_fiterr.quantile(.99)),
           "seasons": {}, "pooled": {}}
    rows = []
    for s in tests:
        train = m[m.season.isin(dev[:dev.index(s)])]
        w = best_w(train)
        w_close = best_w(train.dropna(subset=["close_h"]), "close") if train.close_h.notna().any() else np.nan
        sub = m[m.season == s].copy()
        sub["w"], sub["w_close"] = w, w_close
        bh, ba = blend(sub, w)
        sub["blend_h"], sub["blend_a"] = bh, ba
        if not np.isnan(w_close):
            ch, ca = blend(sub, w_close, "close")
            sub["blendc_h"], sub["blendc_a"] = ch, ca
        rows.append(sub)
        res["seasons"][s] = {"n": int(len(sub)), "w": w, "w_close": None if np.isnan(w_close) else w_close,
                             "mean_goals": float(np.r_[sub.hg, sub.ag].mean()),
                             "mean_pi": float(np.r_[sub.pi_h, sub.pi_a].mean()),
                             "mean_pre": float(np.r_[sub.pre_h, sub.pre_a].mean())}
        for src in ("pi", "pre", "blend"):
            mt = metrics(sub, rho, sub[f"{src}_h"], sub[f"{src}_a"])
            res["seasons"][s][src] = {"ll": float(mt["ll"].mean()), "brier": float(mt["brier"].mean())}
    t = pd.concat(rows, ignore_index=True)
    t.to_csv(OUT / "test_matches.csv", index=False)
    ev = np.r_[t.season + "_" + t.event.astype(str), t.season + "_" + t.event.astype(str)]
    mt = {src: metrics(t, rho, t[f"{src}_h"], t[f"{src}_a"]) for src in ("pi", "pre", "blend")}
    for src in mt:
        res["pooled"][src] = {"ll": float(mt[src]["ll"].mean()), "brier": float(mt[src]["brier"].mean()),
                              "rmse_goals": float(np.sqrt(mt[src]["se"].mean())),
                              "ll_cs": float(mt[src]["ll_cs"].mean())}
    for a, b in (("pre", "pi"), ("blend", "pi"), ("blend", "pre")):
        for k in ("ll", "brier"):
            d = mt[a][k] - mt[b][k]
            res["pooled"][f"{a}_minus_{b}_{k}"] = {"mean": float(d.mean()), "ci95": boot_diff(d, ev)}
    # calibration of P(clean sheet) by decile of the pi prediction's own bins
    cal = {}
    for src in mt:
        p, y = mt[src]["cs_p"], mt[src]["cs_y"]
        q = pd.qcut(p, 10, labels=False, duplicates="drop")
        cal[src] = pd.DataFrame({"p": p, "y": y, "q": q}).groupby("q").agg(pred=("p", "mean"), obs=("y", "mean"),
                                                                             n=("y", "size")).round(3).to_dict("list")
    res["cs_calibration"] = cal
    # closing upper bound, 2019-20 onward (same matches for all four)
    c = t.dropna(subset=["close_h", "blendc_h"])
    ev_c = np.r_[c.season + "_" + c.event.astype(str), c.season + "_" + c.event.astype(str)]
    mc = {src: metrics(c, rho, c[f"{src}_h"], c[f"{src}_a"]) for src in ("pi", "pre", "close", "blend", "blendc")}
    res["closing_subset"] = {"n_matches": int(len(c)), "seasons": sorted(c.season.unique().tolist()),
                             **{src: {"ll": float(v["ll"].mean()), "brier": float(v["brier"].mean())}
                                for src, v in mc.items()}}
    d = mc["close"]["ll"] - mc["pre"]["ll"]
    res["closing_subset"]["close_minus_pre_ll"] = {"mean": float(d.mean()), "ci95": boot_diff(d, ev_c)}
    # level-corrected pi: scale by goals / pi-lambda over the training seasons (walk-forward). Tests whether the
    # odds' edge is only the scoring level.
    lc = []
    for s in tests:
        tr = m[m.season.isin(dev[:dev.index(s)])]
        k = np.r_[tr.hg, tr.ag].sum() / np.r_[tr.pi_h, tr.pi_a].sum()
        sub = t[t.season == s]
        lc.append(pois_ll(np.r_[sub.hg, sub.ag], k * np.r_[sub.pi_h, sub.pi_a]))
    res["pooled"]["pi_level_corrected"] = {"ll": float(np.concatenate(lc).mean())}
    # in-sample (dev seasons 2016-17..2024-25 only) bias check: mean ratio goals / lambda
    d0 = m[m.season != "2026-27"]
    res["bias_dev"] = {src: float(np.r_[d0.hg, d0.ag].sum() / np.r_[d0[f"{src}_h"], d0[f"{src}_a"]].sum())
                       for src in ("pi", "pre")}
    res["corr_log_pi_pre"] = float(np.corrcoef(np.log(np.r_[m.pi_h, m.pi_a]), np.log(np.r_[m.pre_h, m.pre_a]))[0, 1])
    json.dump(res, open(OUT / "results.json", "w"), indent=1)
    print(json.dumps({k: v for k, v in res.items() if k not in ("cs_calibration",)}, indent=1))


if __name__ == "__main__":
    sys.exit(main())
