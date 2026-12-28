"""RESEARCH, exploratory. The player's own defcon rate in the bonus ranking, inside the full points simulation of v2 with the match's own odds. Starters; both arms fit the bonus model on the same rows."""
import sys, warnings, pickle; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent)); warnings.filterwarnings("ignore")
import importlib, lib_player as L, numpy as np, pandas as pd
from joblib import Parallel, delayed
V = L.mod("v2", "analysis/48_xp_model_v2.py"); D = importlib.import_module("135_sub_defcon"); SE = L.DEV[1:]+["2025-26"]
STAT0, feat0 = list(V.STAT), V.features; PR = {"DEF": 7., "MID": 8., "FWD": 5.}      # rough actions per 90, only a shrinkage target
def feats(d, pri, km):
    F, S = feat0(d, pri, km); r = np.log((d.D200_num.fillna(0)+d.position.map(PR).fillna(1)*5)/(d.D200_min.fillna(0)/90+5)/d.position.map(PR).fillna(1))
    F["dcD"], F["dcM"] = r*(d.position == "DEF"), r*d.position.isin(["MID", "FWD"]); return F, S
def fold(ts):
    d = D.load(); d = d[d.season <= ts].reset_index(drop=True); M = pickle.load(open(L.R/f"model_v2_odds_{ts}.pkl", "rb")); M["cfg"] = V.Cfg()
    pool = pd.concat([pd.read_parquet(L.R/f"idx_v2_odds_{t}.parquet") for t in L.DEV if t < ts]); M["cal"] = {"goal_open": V.X13.fit_calibration(pool, "ehat_goal_open", "tgt_np_goals", "spline"), "assist": V.X13.fit_calibration(pool, "ehat_assist", "assists", "spline")}
    te = d[(d.season == ts) & (d.started == 1)]; P = np.load(L.R/f"pmin_new_lam_{ts}.npy"); assert P.shape[1] == len(te)
    a = d[(d.season < ts) & (d.season >= "2018-19")]; F, _ = feats(a, M["pri"], M["kmap"]); out = te[["season", "round", "fixture", "element", "position", "total_points", "bonus"]].copy()
    V.features = feats; bp = V.X13.fit_bonus(a, F, True, np.random.default_rng(1)); s = a[a.started == 1]; B, fx = V.X13.bonus_rows(s, F); f = lambda c: s[c].to_numpy(float); bps = f("bps")+np.random.default_rng(2).random(len(s))*1e-3
    for n, st in (("old", STAT0), ("new", STAT0+["dcD", "dcM"])):
        FF = pd.concat([s[["log_lamf", "log_lama"]], F.loc[s.index, st[2:]]], axis=1); mu = FF.mean(); X = V.bonus_x(M["cfg"], B, f("minutes"), f("red_cards"), f("penalties_missed"), f("own_goals"), list((FF-mu).to_numpy().T))
        be, cov = V.X13.fit_pl(X, fx, bps); M["bonus"] = {**bp, "beta": be, "cov": cov, "mu": mu}; V.STAT = st
        r = V.predict_rows(M, te, np.random.default_rng(7), P, J=40, R=75); out[n], out["b_"+n] = r.xp.to_numpy(), r.e_bonus.to_numpy()
    return out
if __name__ == "__main__":
    me = importlib.import_module(Path(__file__).stem); x = pd.concat(Parallel(4)(delayed(me.fold)(t) for t in SE), ignore_index=True); x.to_parquet(L.R/"sub_bonus.parquet")
    for nm, z in (("2020-21..2024-25", x[x.season < "2025-26"]), ("2025-26", x[x.season == "2025-26"])):
        print(nm, len(z)); print(pd.DataFrame({k: L.metrics(z, k) for k in ("old", "new")}).T.round(4).to_string())
        # only the bonus part changes: use old xp + change in expected bonus so that simulation noise in the rest cancels
        z = z.assign(adj=z.old+z.b_new-z.b_old)
        for g, q in [("all", z)]+[(p, z[z.position == p]) for p in ("GKP", "DEF", "MID", "FWD")]: print("  %s bonus MSE %+.4f (%+.4f to %+.4f)" % (g, *L.boot(q, "b_new", "b_old", "bonus")), "| points MSE %+.4f (%+.4f to %+.4f)" % L.boot(q, "adj", "old"), "| actual/predicted bonus old %.3f new %.3f, sd of change %.3f" % (q.bonus.sum()/q.b_old.sum(), q.bonus.sum()/q.b_new.sum(), (q.b_new-q.b_old).std()))
        print("  seasons, points MSE", ((z.adj-z.total_points)**2-(z.old-z.total_points)**2).groupby(z.season).mean().round(4).to_dict())
