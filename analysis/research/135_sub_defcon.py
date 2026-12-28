"""RESEARCH. Does a team x opponent forecast of defensive volume improve the defcon model? (docs/SUBMODELS_PLAN.md D1)
Usage: 135_sub_defcon.py dev | conf. Log loss of reaching the threshold, starters, actual minutes; baseline = live defcon model (48, Cfg.dc) with own odds."""
import os, sys, warnings; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent)); warnings.filterwarnings("ignore")
import lib_player as L, numpy as np, pandas as pd
from joblib import Parallel, delayed; from scipy.optimize import minimize; from scipy.stats import nbinom
V = L.mod("v2", "analysis/48_xp_model_v2.py"); CM = ("cbi", "tk", "rc")

def load():
    d = pd.read_parquet(L.R/"apps.parquet").reset_index(drop=True); h = pd.read_parquet(L.ROOT/"data/models_v2/dc_history.parquet")
    d = pd.concat([d, V.dc_features(d, h)], axis=1); d["was_home"] = d.was_home.astype(bool)
    d = d.merge(pd.read_parquet(L.R/"extra.parquet", columns=L.KEY+["odds_f", "odds_a"]), on=L.KEY, how="left")
    if not os.environ.get("NOODDS"): d["lam_f"], d["lam_a"] = d.odds_f.fillna(d.lam_f), d.odds_a.fillna(d.lam_a)      # NOODDS: rates from past matches only, as for gameweeks 2-8
    d = V.set_team_rates(d, True)
    t = pd.read_parquet(L.R/"sub_team_pred.parquet"); t = t[t.fixture.notna()]; t["was_home"] = t.home == 1
    d = d.merge(t[["season", "fixture", "was_home"]+[f"{k}{s}" for k in CM for s in ("_y", "_r200", "_r400", "_all", "_rf", "_ra")]], on=["season", "fixture", "was_home"], how="left")
    n_ = pd.read_parquet(L.R/"sub_team.parquet", columns=["season", "fixture", "home_team", "away_team"]).dropna(); n_ = pd.concat([n_.assign(was_home=h, team=n_[c]) for h, c in ((True, "home_team"), (False, "away_team"))]).reset_index(drop=True)
    n_ = n_.merge(t[["season", "fixture", "was_home"]+[k+"_r200" for k in CM]], on=["season", "fixture", "was_home"]); ix = n_.groupby(["season", "team"]).sample(frac=1, random_state=5).index; so = n_.sort_values(["season", "team"], kind="stable")
    so[["s_"+k for k in CM]] = n_.loc[ix, [k+"_r200" for k in CM]].to_numpy(); d = d.merge(so[["season", "fixture", "was_home"]+["s_"+k for k in CM]], on=["season", "fixture", "was_home"], how="left")
    D = d.position == "DEF"; d["V_shuf"] = d.s_cbi+d.s_tk+np.where(D, 0, d.s_rc)
    for s in ("_y", "_r200", "_r400", "_all", "_rf", "_ra"): d["V"+s] = d["cbi"+s]+d["tk"+s]+np.where(D, 0, d["rc"+s])
    # volume of the player's own team in the matches behind his 200-day rate (same decay, same weights), as of the deadline
    x = d.sort_values(["code", "kickoff_time", "fixture"]); ok = x.dc_y.notna() & x.V_y.notna()
    day = ((x.kickoff_time-pd.Timestamp("2010-01-01")).dt.total_seconds()/86400).to_numpy()
    B1 = L.mod("b1", "analysis/01_build_scorer_assist_dataset.py")
    pre, _, _ = B1.decayed_pre(x.code.to_numpy(np.int64), day, np.c_[np.where(ok, x.V_y*x.minutes, 0), np.where(ok, x.minutes, 0)].astype(float), V.DC_HL)
    q = pd.DataFrame(pre, index=x.index, columns=["vn", "vm"]).groupby([x.code, x.season, x["round"]]).transform("first"); d["vn"], d["vm"] = q.vn, q.vm
    return d[d.season >= "2017-18"].reset_index(drop=True)

def fold(ts, lo, hi):
    d = load(); d = d[d.dc_y.notna()]; tr = d[(d.season < ts) | ((d.season == ts) & (d["round"] < lo))]; te = d[(d.season == ts) & d["round"].between(lo, hi) & (d.started == 1)]
    w = .5**((int(ts[:4])-tr.season.str[:4].astype(int)).to_numpy()/V.DC_SEASON_HL) if lo > 1 else V.recency(tr.season, ts, V.DC_SEASON_HL)
    prior = ((tr.dc_y*w).groupby(tr.position).sum()/(tr.e*w).groupby(tr.position).sum()).to_dict()
    vb = {k: tr.V_y[(tr.position == "DEF") == k].tail(4000).mean() for k in (True, False)}
    def ex(a, n):
        D = (a.position == "DEF").to_numpy(); b = np.where(D, vb[True], vb[False]); seen = np.log((a.vn+b*450)/(a.vm+450))        # shrunk to the league level with 5 matches
        lg = lambda c: np.log(a[c].fillna(pd.Series(b, a.index))).to_numpy()
        oth = np.log((a.V_y-a.dc_y).clip(lower=5).fillna(pd.Series(b, a.index))).to_numpy()
        r2 = lambda v: np.c_[np.where(D, v, 0), np.where(D, 0, v)]
        seen, oth = np.asarray(seen), np.asarray(oth)
        z = {"base": np.zeros((len(a), 0)), "volume": lg("V_r200")-np.log(b), "match-up": lg("V_r200")-seen, "match-up by pos": r2(lg("V_r200")-seen), "match-up 400d by pos": r2(lg("V_r400")-seen),
                "volume + seen by pos": np.c_[r2(lg("V_r200")-np.log(b)), r2(seen-np.log(b))], "opponent rolling by pos": r2(lg("V_ra")-np.log(b)),
                "PLACEBO another match's forecast": np.c_[r2(lg("V_shuf")-np.log(b)), r2(seen-np.log(b))],
                "components by pos": np.c_[tuple(r2(lg(k+"_r200")) for k in CM)+(r2(seen),)],
                "CEILING actual team-mates' volume": r2(oth-seen)}[n]
        return np.asarray(z).reshape(len(a), -1)
    out = []
    for n in ("base", "volume", "match-up", "match-up by pos", "match-up 400d by pos", "volume + seen by pos", "PLACEBO another match's forecast", "opponent rolling by pos", "components by pos", "CEILING actual team-mates' volume"):
        des = lambda a: np.c_[V.dc_design(a, prior), ex(a, n), np.log(a.e)]
        X, Z, lm = des(tr), des(te), np.log(tr.e.to_numpy(float)); mu, sd = X.mean(0), X.std(0); mu[0], sd[0] = 0, 1; sd[sd == 0] = 1
        r = minimize(V._dc_nll, np.zeros(X.shape[1]+1), args=((X-mu)/sd, tr.dc_y.to_numpy(float), lm, w/w.mean()), jac=True, method="L-BFGS-B", options={"maxiter": 2000, "ftol": 1e-13, "gtol": 1e-6*len(tr)**.5}).x
        m = np.exp((Z-mu)/sd@r[:-1])*te.e.to_numpy(); a = np.exp(-r[-1]); thr = np.where(te.position == "DEF", 10, 12); p = np.clip(nbinom.sf(thr-1, a, a/(a+m)), 1e-5, 1-1e-5); hit = (te.dc_y >= thr).to_numpy().astype(int)
        pu = np.zeros(len(te)); st = tr[tr.started == 1]
        for ps in ("DEF", "MID", "FWD"):
            i = (te.position == ps).to_numpy()
            for q in np.quantile(st.minutes[st.position == ps], np.arange(.025, 1, .05))/90: mq = m[i]/np.exp((1+(r[:-1]/sd)[-1])*np.log(te.e.to_numpy()[i]/q)); pu[i] += nbinom.sf(thr[i]-1, a, a/(a+mq))/20
        out.append(te[["season", "round", "fixture", "element", "position", "total_points"]].assign(m=n, mu=m, p=p, pu=pu, y=te.dc_y, hit=hit, ll=np.where(hit == 1, np.log(p), np.log(1-p)), k=X.shape[1], blk=ts if hi > 38 else f"{lo}-{hi}", coef=str(np.round((r[:-1]/sd)[8-1:-1], 2).tolist())))
    return pd.concat(out)

def report(r):
    key = ["season", "fixture", "element"]; B = r[r.m == "base"].set_index(key); rg = np.random.default_rng(0); rows = []
    for n, g in r.groupby("m", sort=False):
        x = g.set_index(key); d = x.ll-B.ll.loc[x.index]; q = d.groupby(["season", "fixture"]).sum(); z = q.to_numpy()[rg.integers(0, len(q), (2000, len(q)))].sum(1); s = d.groupby(x.blk).sum()
        c = lambda P: np.corrcoef(x.p[P], x.hit[P])[0, 1]; D = x.position == "DEF"
        rows.append((n, x.k.iloc[0]-B.k.iloc[0], -x.ll.mean(), d.sum(), *np.percentile(z, [2.5, 97.5]), f"{(s > 0).sum()}/{len(s)}", *s.round(1), d[D].sum(), d[~D].sum(), c(D), c(~D), x.hit[D].sum()/x.p[D].sum(), x.hit[~D].sum()/x.p[~D].sum()))
    return pd.DataFrame(rows, columns=["model", "k", "logloss", "gain", "lo", "hi", "better", *s.index, "g DEF", "g MF", "corr DEF", "corr MF", "o/p DEF", "o/p MF"])

if __name__ == "__main__":
    import importlib; me = importlib.import_module(Path(__file__).stem); mode = sys.argv[1]
    F = [(s, 1, 50) for s in L.DEV[1:]] if mode == "dev" else [("2025-26", a, b) for a, b in ((1, 4), (5, 8), (9, 13), (14, 18), (19, 23), (24, 28), (29, 33), (34, 38))]
    r = pd.concat(Parallel(5)(delayed(me.fold)(*f) for f in F)); r.to_parquet(L.R/f"sub_defcon_{mode}{'_noodds' if os.environ.get('NOODDS') else ''}.parquet"); pd.set_option("display.width", 260); print(report(r).round(3).to_string(index=False))
    print(r[r.k > r.k.min()].groupby("m", sort=False).coef.last().to_string())
