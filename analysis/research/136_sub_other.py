"""RESEARCH. Other sub-models: shots on target faced -> saves, referee and fouls -> yellow cards, penalties by team and referee (docs/SUBMODELS_PLAN.md step 4). Usage: 136_sub_other.py [2025-26]"""
import sys, warnings; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent)); warnings.filterwarnings("ignore")
import lib_player as L, numpy as np, pandas as pd
from joblib import Parallel, delayed
V = L.mod("v2", "analysis/48_xp_model_v2.py"); KS = ["sot", "shots", "fouls", "yellows", "pens", "corners"]

def referee():
    """Referee's lagged yellows (relative to the teams' forecast) and penalties per match, shrunk; matches before the deadline only."""
    m = pd.read_parquet(L.R/"sub_team.parquet"); m["Referee"] = m.Referee.str.strip(); p = pd.read_parquet(L.R/"sub_team_pred.parquet"); M = len(m)
    m["ey"] = p.yellows_r400.to_numpy()[:M]+p.yellows_r400.to_numpy()[M:]; m["ey"] = m.ey.fillna((m.HY+m.AY).groupby(m.season).transform("mean")); m["yy"], m["pp"], m["ff"], m["fe"] = m.HY+m.AY, m.home_n_pen+m.away_n_pen, m.HF+m.AF, (p.fouls_r400.to_numpy()[:M]+p.fouls_r400.to_numpy()[M:])
    m["fe"] = m.fe.fillna(m.ff.mean()); R = []
    for r, g in m[m.fixture.notna()].groupby("Referee"):
        h = m[m.Referee == r]
        for i, dl in zip(g.index, g.deadline):
            q = h[(h.t < dl)]; w = .5**((dl-q.t).dt.days/730); R.append((i, ((q.yy*w).sum()+40)/((q.ey*w).sum()+40), ((q.pp*w).sum()+6*.25)/(w.sum()+6), ((q.ff*w).sum()+200)/((q.fe*w).sum()+200), w.sum()))
    R = pd.DataFrame(R, columns=["i", "ref_y", "ref_p", "ref_f", "ref_n"]).set_index("i"); return m[["season", "fixture", "HY", "AY", "ey"]].join(R, how="inner")

def load(ts):
    d = pd.read_parquet(L.R/"apps.parquet", filters=[("season", "<=", ts)]).reset_index(drop=True); d["was_home"] = d.was_home.astype(bool)
    d = d.merge(pd.read_parquet(L.R/"extra.parquet", columns=L.KEY+["odds_f", "odds_a"]), on=L.KEY, how="left"); d["lam_f"], d["lam_a"] = d.odds_f.fillna(d.lam_f), d.odds_a.fillna(d.lam_a); d = V.set_team_rates(d, True)
    t = pd.read_parquet(L.R/"sub_team_pred.parquet"); t = t[t.fixture.notna()].copy(); t["was_home"] = t.home == 1; c = [f"{k}{s}" for k in KS for s in ("_y", "_r400")]
    d = d.merge(t[["season", "fixture", "was_home"]+c], on=["season", "fixture", "was_home"], how="left"); t["was_home"] = ~t.was_home
    d = d.merge(t[["season", "fixture", "was_home"]+c].rename(columns={x: "opp_"+x for x in c}), on=["season", "fixture", "was_home"], how="left")
    return d.merge(referee().drop(columns=["HY", "AY", "ey"]), on=["season", "fixture"], how="left")

def one(ts):
    d = load(ts); tr = d.season < ts; d = d.assign(sub=1.-d.started, sub_lm=(1.-d.started)*np.log(d.e)); pri = V.priors(d[tr]); km = V.X13.estimate_k_full(pd.read_parquet(L.R/"split_half.parquet"), int(ts[:4])-1)
    F, _ = V.features(d, pri, km); A = pd.concat([d, F], axis=1); A = A.loc[:, ~A.columns.duplicated()]; lg = lambda c, e=0.: np.log(A[c].astype(float)+e)
    A = A.assign(sotf=lg("opp_sot_r400"), sotrel=lg("opp_sot_r400")-A.log_lama, a_sot=lg("opp_sot_y", .3), shf=lg("opp_shots_r400"), yf=lg("yellows_r400"), ff=lg("fouls_r400"), of_=lg("opp_fouls_r400"), ry=np.log(A.ref_y.fillna(1)), rf=np.log(A.ref_f.fillna(1)), rp=np.log(A.ref_p.fillna(.25)),
                 a_y=np.log((A.yellows_y-A.yellow_cards).clip(lower=0)+.5), pf=lg("pens_r400"), a_p=lg("pens_y", .05), sup=(A.log_lamf-A.log_lama).abs())
    T = {"saves": {"SoT forecast": ["sotf"], "SoT + shots forecast": ["sotf", "shf"], "CEILING actual SoT": ["a_sot"]},
         "yellow": {"team x opp yellows": ["yf"], "team x opp fouls": ["ff"], "referee": ["ry"], "yellows + referee": ["yf", "ry"], "yellows + referee + closeness": ["yf", "ry", "sup"], "yellows + fouls + referee": ["yf", "ff", "ry"], "CEILING actual team-mates' yellows": ["a_y"]},
         "pen_att": {"team x opp penalties": ["pf"], "referee": ["rp"], "team + referee": ["pf", "rp"], "CEILING actual penalties": ["a_p"]}}
    out = []
    for comp, E in T.items():
        s = V.specs(V.Cfg())[comp]; te = A[(A.season == ts) & (A.started == 1) & ((A.position == "GKP") if comp == "saves" else (A.position != "GKP"))]; Y = te[s["y"]].to_numpy(float); Y = (Y > 0).astype(float) if s.get("binary") else Y
        T_ = A[tr & ((A.position == "GKP") if s["rows"] == "gk" else True)]; T_ = T_[T_[s["y"]].notna()]
        for n, add in {"base": [], **E}.items():
            f = V.fit_glm(T_, {**s, "x": s["x"]+add}); X = te.assign(const=1., log_minutes=np.log(te.e))[f["names"]].to_numpy(float); mu = np.exp(X@f["beta"])*te.e.to_numpy()
            ll = np.where(Y == 1, np.log(-np.expm1(-mu)), -mu) if s.get("binary") else Y*np.log(mu)-mu
            out.append(pd.DataFrame({"comp": comp, "m": n, "season": ts, "fixture": te.fixture.to_numpy(), "element": te.element.to_numpy(), "p": -np.expm1(-mu) if s.get("binary") else mu, "y": Y, "ll": ll}))
    return pd.concat(out)

if __name__ == "__main__":
    import importlib; me = importlib.import_module(Path(__file__).stem); R4 = importlib.import_module("134_sub_goals"); SE = sys.argv[1:] or L.DEV
    r = pd.concat(Parallel(6)(delayed(me.one)(t) for t in SE)); r.to_parquet(L.R/f"sub_other_{'dev' if len(SE) > 1 else SE[0]}.parquet"); pd.set_option("display.width", 220); print(R4.report(r).round(3).to_string(index=False))
