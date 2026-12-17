#!/usr/bin/env python3
"""Player backtest at horizon 1 with odds-implied team goal means in place of the pi-rating ones (research).

Follows docs/ODDS_TEAM_XG.md (analysis/39_odds_team_xg.py). Plug-in test: the saved walk-forward fold models
(13_xp_model.py, dev folds 2019-20..2024-25) are used unchanged. They were trained and calibrated on pi-rating
lambdas. For each season the h = 1 horizon rows (22_build_horizon_rows.py) are predicted twice with the seed
24_predict_horizons.py uses:
  pi    rows as they are. Compared with data/analysis/xp_predictions_dev.parquet: those were made on the old Mac
        and a Windows rerun does not reproduce them bit for bit (minutes ensemble and simulation drift, xP
        correlation about 0.996, mean shift about 0.002). The script stops if xP correlation < 0.99 or
        |mean shift| > 0.01, and records the drift. Both variants run on this machine, so the comparison is paired.
  odds  xg_for_pi / xg_against_pi replaced by the Friday market-average odds means (39's pre_h / pre_a), and
        supremacy / total_goals (minutes-model features) recomputed from them.
Common random numbers, so the difference is the lambdas alone. 2025-26 (sealed) is not read or scored.

Scored like FPL Bench: RMSE of total points over player-fixtures whose owner share at the deadline is >= 1%,
and over all rows. Owner share = selected / (sum of selected over the round's rows / 15), because each squad
holds 15 players (a slight overstatement, as players without a row are left out of the sum).
CIs: block bootstrap over (season, gameweek).
--level-matched: the odds means are first multiplied, per test season S, by one factor
k_S = sum(pi means) / sum(odds means) over all fixtures of 2016-17 .. S-1 (walk-forward, from 39's matches.csv).
The models then see pi's goal level, and the odds only contribute relative strength. This is variant 2 of
this experiment.
Output: data/analysis/odds_team_xg/player_h1[_level].parquet, player_h1[_level].json.
Run: PYTHONUTF8=1 .venv/Scripts/python.exe analysis/40_odds_player_backtest.py [--seasons a,b] [--level-matched]
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
AN = ROOT / "data" / "analysis"
OUT = AN / "odds_team_xg"
sp = importlib.util.spec_from_file_location("x13", ROOT / "analysis" / "13_xp_model.py")
X13 = importlib.util.module_from_spec(sp)
sp.loader.exec_module(X13)
sp = importlib.util.spec_from_file_location("x24", ROOT / "analysis" / "24_predict_horizons.py")
X24 = importlib.util.module_from_spec(sp)
sp.loader.exec_module(X24)
DEV = ["2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25"]
RNG = np.random.default_rng(20261217)


def odds_lambdas():
    """(season, fixture, was_home) -> odds goals for / against, from 39's matches.csv."""
    m = pd.read_csv(OUT / "matches.csv")[["season", "home", "away", "pre_h", "pre_a"]]
    rat = pd.read_csv(ROOT / "data/ratings_eval/fpl_team_fixture_ratings.csv")
    rat = rat[rat.season.isin(DEV) & rat.was_home]
    cw = pd.read_csv(ROOT / "data/crosswalk/team_crosswalk.csv")[["season", "fpl_team_id", "us_team"]]
    rat = rat.merge(cw.rename(columns={"us_team": "home"}), on=["season", "fpl_team_id"]) \
             .merge(cw.rename(columns={"fpl_team_id": "fpl_opp_id", "us_team": "away"}), on=["season", "fpl_opp_id"])
    j = rat[["season", "fixture", "home", "away"]].merge(m, on=["season", "home", "away"], validate="one_to_one")
    h = pd.DataFrame({"season": j.season, "fixture": j.fixture, "was_home": True, "o_for": j.pre_h, "o_against": j.pre_a})
    a = pd.DataFrame({"season": j.season, "fixture": j.fixture, "was_home": False, "o_for": j.pre_a, "o_against": j.pre_h})
    return pd.concat([h, a], ignore_index=True)


def level_factor(season):
    """Walk-forward factor that puts the odds means on pi's level: training seasons before `season` only."""
    m = pd.read_csv(OUT / "matches.csv")
    tr = m[m.season < season]
    return float((tr.pi_h.sum() + tr.pi_a.sum()) / (tr.pre_h.sum() + tr.pre_a.sum()))


def swap(te, lam, k=1.0):
    lam = lam.assign(o_for=lam.o_for * k, o_against=lam.o_against * k)
    t = te.merge(lam, on=["season", "fixture", "was_home"], how="left", validate="many_to_one")
    miss = int(t.o_for.isna().sum())
    if miss:
        sys.exit(f"{miss} rows without odds lambdas; stopping")
    t["xg_for_pi"], t["xg_against_pi"] = t.o_for, t.o_against
    t["supremacy"] = t.xg_for_pi - t.xg_against_pi
    t["total_goals"] = t.xg_for_pi + t.xg_against_pi
    return t.drop(columns=["o_for", "o_against"])


def boot(d, keys, n=2000):
    k = pd.Series(keys).astype("category").cat.codes.values
    K = k.max() + 1
    s, c = np.bincount(k, weights=d, minlength=K), np.bincount(k, minlength=K)
    idx = RNG.integers(0, K, size=(n, K))
    return [float(x) for x in np.percentile(s[idx].sum(1) / c[idx].sum(1), [2.5, 97.5])]


def main():
    args = sys.argv[1:]
    seasons = args[args.index("--seasons") + 1].split(",") if "--seasons" in args else DEV
    assert not set(seasons) - set(DEV), "dev seasons only (2025-26 is sealed)"
    hz = pd.read_parquet(AN / "horizon_rows.parquet")
    hz = hz[hz.season.isin(seasons) & (hz.horizon == 1)]
    full = X13.load("2024-25")   # dev rows only; relative row order and league yellow rates as in 24
    lg_yel = full.drop_duplicates("deadline").set_index("deadline").log_lg_yel
    order = pd.Series(np.arange(len(full)), index=pd.MultiIndex.from_frame(full[["season", "element", "fixture"]]))
    lam = odds_lambdas()
    level = "--level-matched" in args
    sfx = "_level" if level else ""
    kf = {}
    out, drift = [], {}
    for s in seasons:
        M = X13.load_model("dev", s)
        ref = pd.read_parquet(AN / "xp_predictions_dev.parquet", columns=["season", "element", "fixture"] + X24.RES)
        ref = ref[ref.season == s]
        te0 = hz[hz.season == s].copy()
        te0["_o"] = order.reindex(pd.MultiIndex.from_frame(te0[["season", "element", "fixture"]])).to_numpy()
        te0 = te0.sort_values("_o").reset_index(drop=True)
        seed = X13.SEED + 7 * int(s[:4]) + 1000
        res = {}
        k = level_factor(s) if level else 1.0
        kf[s] = k
        for v, te in (("pi", te0.copy()), ("odds", swap(te0.copy(), lam, k))):
            te = X13.prepare(te, lg_yel)
            r, _, _ = X13.predict_rows(M, te, np.random.default_rng(seed))
            res[v] = pd.concat([te[X24.KEEP + ["selected", "xg_for_pi", "xg_against_pi"]], r[X24.RES]], axis=1)
        j = res["pi"].merge(ref, on=["season", "element", "fixture"], suffixes=("", "_ref"))
        corr = float(np.corrcoef(j.xp, j.xp_ref)[0, 1])
        shift = float((j.xp - j.xp_ref).mean())
        drift[s] = {"rows": int(len(j)), "xp_corr": corr, "xp_mean_shift": shift,
                    "xp_max_abs": float((j.xp - j.xp_ref).abs().max()), "exact": bool((j.xp == j.xp_ref).all())}
        if not (len(j) == len(ref) == len(res["pi"]) and corr >= 0.99 and abs(shift) <= 0.01):
            sys.exit(f"{s}: pi run too far from xp_predictions_dev ({drift[s]}); stopping")
        p, o = res["pi"], res["odds"]
        assert (p[["element", "fixture"]].values == o[["element", "fixture"]].values).all()
        d = p[X24.KEEP + ["selected", "xg_for_pi", "xg_against_pi"]].rename(
            columns={"xg_for_pi": "lam_pi", "xg_against_pi": "lama_pi"})
        d["lam_odds"], d["lama_odds"] = o.xg_for_pi.values, o.xg_against_pi.values
        for c in ("xp", "e_goals", "e_assists", "e_cs", "e_app", "e_minutes", "e_bonus"):
            d[f"{c}_pi"], d[f"{c}_odds"] = p[c].values, o[c].values
        print(f"{s}: pi vs stored dev predictions {drift[s]}; mean xP pi {p.xp.mean():.4f} odds {o.xp.mean():.4f}",
              flush=True)
        out.append(d)
    d = pd.concat(out, ignore_index=True)
    d = d[d.total_points.notna()].copy()
    mgr = d.groupby(["season", "round"]).selected.transform("sum") / 15
    d["own_pct"] = 100 * d.selected / mgr
    d.to_parquet(OUT / f"player_h1{sfx}.parquet", index=False)

    res = {"note": "plug-in: fold models trained on pi lambdas; odds swapped in at prediction only",
           "level_matched": level, "level_factor": kf, "pi_rerun_vs_stored": drift, "by": {}}
    for name, sub in (("owned_ge1pct", d[d.own_pct >= 1]), ("all_rows", d)):
        keys = sub.season + "_" + sub["round"].astype(str)
        e_pi, e_od = (sub.total_points - sub.xp_pi) ** 2, (sub.total_points - sub.xp_odds) ** 2
        r = {"n": int(len(sub)), "rmse_pi": float(np.sqrt(e_pi.mean())), "rmse_odds": float(np.sqrt(e_od.mean())),
             "mae_pi": float((sub.total_points - sub.xp_pi).abs().mean()),
             "mae_odds": float((sub.total_points - sub.xp_odds).abs().mean()),
             "mse_odds_minus_pi": float((e_od - e_pi).mean()), "mse_diff_ci95": boot((e_od - e_pi).values, keys.values),
             "bias_pi": float((sub.total_points - sub.xp_pi).mean()),
             "bias_odds": float((sub.total_points - sub.xp_odds).mean()), "seasons": {}, "positions": {}}
        for k, g in sub.groupby("season"):
            r["seasons"][k] = {"n": int(len(g)), "rmse_pi": float(np.sqrt(((g.total_points - g.xp_pi) ** 2).mean())),
                               "rmse_odds": float(np.sqrt(((g.total_points - g.xp_odds) ** 2).mean()))}
        for k, g in sub.groupby("position"):
            r["positions"][k] = {"n": int(len(g)), "rmse_pi": float(np.sqrt(((g.total_points - g.xp_pi) ** 2).mean())),
                                 "rmse_odds": float(np.sqrt(((g.total_points - g.xp_odds) ** 2).mean()))}
        # per-gameweek RMSE averaged over gameweeks (how FPL Bench averages)
        gw = sub.assign(a=e_pi, b=e_od).groupby(["season", "round"])[["a", "b"]].mean() ** 0.5
        r["mean_gw_rmse_pi"], r["mean_gw_rmse_odds"] = float(gw.a.mean()), float(gw.b.mean())
        r["gw_odds_better_share"] = float((gw.b < gw.a).mean())
        res["by"][name] = r
    json.dump(res, open(OUT / f"player_h1{sfx}.json", "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
