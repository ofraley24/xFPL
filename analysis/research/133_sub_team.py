"""RESEARCH. Team-level sub-models for corners, corner xG, shots on target, fouls and defensive actions (docs/SUBMODELS_PLAN.md step 1). -> data/research/sub_team_pred.parquet"""
import sys, warnings; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent)); warnings.filterwarnings("ignore")
import lib_team as T, numpy as np, pandas as pd, statsmodels.api as sm
from joblib import Parallel, delayed
m = pd.read_parquet(T.R/"sub_team.parquet"); M = len(m)
Y = {"corners": ("HC", "AC"), "cor_xg": ("home_x_cor", "away_x_cor"), "cor_shots": ("home_n_cor", "away_n_cor"), "sot": ("HST", "AST"), "shots": ("HS", "AS"), "fouls": ("HF", "AF"), "yellows": ("HY", "AY"),
     "cbi": ("home_cbi", "away_cbi"), "tk": ("home_tk", "away_tk"), "rc": ("home_rc", "away_rc"), "pens": ("home_n_pen", "away_n_pen")}
DEV = ["2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25"]; SE = DEV+["2025-26"]
HL = (200, 400, 800)
def ridge(k, hl):
    a, b = (m[c].to_numpy(float).copy() for c in Y[k]); bad = np.isnan(a) | np.isnan(b); a[bad] = b[bad] = np.nan
    tr = (m.season < "2019-20").to_numpy(); mu = np.nanmean(np.r_[a[tr], b[tr]]); v = np.nanvar(np.r_[a[tr], b[tr]]); info = mu**2/v          # information per match on the log scale
    return T.fit_predict(m, a*1.35/mu, b*1.35/mu, hl=hl, tau_a=.25, tau_d=.25, break_f=.8, prom=(0., 0.), k_obs=info/1.35, h0=.1)*mu/1.35
jobs = [(k, h) for k in Y for h in HL]; res = dict(zip(jobs, Parallel(8)(delayed(ridge)(*j) for j in jobs)))
def long(a, b): return np.r_[np.asarray(a, float), np.asarray(b, float)]
L_ = pd.DataFrame({"mid": long(m.mid, m.mid).astype(int), "season": np.r_[m.season, m.season], "home": long(np.ones(M), np.zeros(M)), "team": np.r_[m.home_team, m.away_team], "opp": np.r_[m.away_team, m.home_team],
                   "t": np.r_[m.t, m.t], "deadline": np.r_[m.deadline, m.deadline], "fixture": long(m.fixture, m.fixture), "Referee": np.r_[m.Referee, m.Referee],
                   "of": np.log(long(m.pre_h, m.pre_a)), "oa": np.log(long(m.pre_a, m.pre_h)), "pf": np.log(long(m.pi_h, m.pi_a)), "pa": np.log(long(m.pi_a, m.pi_h))})
L_["row"] = np.arange(len(L_))
def rolling(k, n=10):
    """Mean of the last n matches played before this deadline: for = team's own, agn = conceded by the opponent."""
    x = L_.assign(y=long(m[Y[k][0]], m[Y[k][1]])); x["ya"] = np.r_[x.y[M:], x.y[:M]]
    f, a = np.full(2*M, np.nan), np.full(2*M, np.nan); G = {t: g.sort_values("t") for t, g in x.dropna(subset=["y", "ya"]).groupby("team")}
    for r, tm, op, dl in zip(x.row, x.team, x.opp, x.deadline):
        if pd.isna(dl): continue
        for who, col, o in ((tm, "y", f), (op, "ya", a)):
            g = G.get(who)
            if g is not None:
                j = g.t.searchsorted(dl); v = g[col].to_numpy()[max(0, j-n):j]
                if len(v) >= 3: o[r] = v.mean()
    return f, a
def ll(y, mu): return y*np.log(mu)-mu
rows, out = [], L_[["mid", "season", "fixture", "home"]].copy()
for k in Y:
    x = L_.assign(y=long(m[Y[k][0]], m[Y[k][1]])); f, a = rolling(k); eps = .02
    x["rf"], x["ra"] = np.log(f+eps), np.log(a+eps)
    for h in HL: x[f"r{h}"] = np.log(np.r_[res[k, h][:, 0], res[k, h][:, 1]])
    spec = {"mean": ["home"], "rolling": ["home", "rf", "ra"], "strength+rolling (idea)": ["home", "rf", "ra", "pf", "pa"], "odds only": ["home", "of", "oa"], **{f"att x def {h}": [f"r{h}"] for h in HL}, "att x def 400 + odds": ["r400", "of", "oa"], "all": ["r400", "of", "oa", "rf", "ra"]}
    z = x[x.season >= "2017-18"].dropna(subset=["y", "rf", "ra", "of", "pf", "r400"]); P = {}
    for n, c in spec.items():
        o = pd.Series(np.nan, z.index)
        for s in SE:
            tr, te = z[z.season < s], z[z.season == s]
            if len(tr): o[te.index] = sm.GLM(tr.y, sm.add_constant(tr[c], has_constant="add"), family=sm.families.Poisson()).fit().predict(sm.add_constant(te[c], has_constant="add"))
        P[n] = o
    P = pd.DataFrame(P); out[k+"_y"] = x.y; out[k] = P["att x def 400 + odds"]; out[k+"_all"] = P["all"]; out[k+"_r200"], out[k+"_r400"] = np.exp(x.r200), np.exp(x.r400); out[k+"_rf"], out[k+"_ra"] = f, a
    dv = z.season.isin(DEV); y = z.y[dv]
    for n in spec:
        p = P[n][dv]; g = ll(y, p)-ll(y, P["mean"][dv]); sg = g.groupby(z.season[dv]).sum()
        rows.append((k, n, 1-((y-p)**2).sum()/((y-P["mean"][dv])**2).sum(), np.corrcoef(p, y)[0, 1], g.sum()/max(y.var()/y.mean(), 1e-9), (sg > 0).sum(), y.mean()/p.mean(), p.std()/p.mean(), y.std()/y.mean()))
r = pd.DataFrame(rows, columns=["target", "model", "R2 v mean", "corr", "quasi-LL gain", "seasons+", "obs/pred", "cv pred", "cv obs"]); pd.set_option("display.width", 220); print(r.round(3).to_string(index=False))
out.to_parquet(T.R/"sub_team_pred.parquet", index=False)
