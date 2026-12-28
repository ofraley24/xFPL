"""RESEARCH, exploratory. Opponent weakness by position (threat and creativity conceded), headers, and defensive volume in the bonus ranking (docs/SUBMODELS_RESULTS.md)."""
import os, sys, warnings; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent)); warnings.filterwarnings("ignore")
import importlib, lib_player as L, numpy as np, pandas as pd
from joblib import Parallel, delayed
V = L.mod("v2", "analysis/48_xp_model_v2.py"); G = importlib.import_module("134_sub_goals"); D = importlib.import_module("135_sub_defcon"); S46 = L.mod("s46", "analysis/46_starter_ranking.py")
OUT = ("DEF", "MID", "FWD")

def conceded(vals, hl=365., k=4.):
    """vals: rows season, fixture, was_home (attacking side), g (group), v. Lagged share of what the opponent concedes that goes to group g, over the league share. Matches before the deadline."""
    m = pd.read_parquet(L.R/"sub_team.parquet", columns=["season", "fixture", "t", "deadline", "home_team", "away_team"]).dropna(subset=["fixture"]); m["fixture"] = m.fixture.astype(int)
    w = vals.pivot_table(index=["season", "fixture", "was_home"], columns="g", values="v", aggfunc="sum", fill_value=0.).reset_index(); gs = [c for c in w if c not in ("season", "fixture", "was_home")]
    w = w.merge(m, on=["season", "fixture"]); w["opp"] = np.where(w.was_home, w.away_team, w.home_team); w = w.sort_values("t").reset_index(drop=True); X = w[gs].to_numpy(float); o = np.full((len(w), len(gs)), np.nan)
    t, dl = w.t.to_numpy(), w.deadline.to_numpy(); lgm = pd.DataFrame(X).shift(20).ewm(halflife=400, min_periods=100).mean().to_numpy()
    for _, ix in w.groupby("opp").indices.items():
        for i in ix:
            j = ix[t[ix] < dl[i]]
            if len(j) and not np.isnan(lgm[i]).any():
                a = .5**((dl[i]-t[j])/np.timedelta64(1, "D")/hl); num = (a[:, None]*X[j]).sum(0)+k*lgm[i]; o[i] = np.log(num/num.sum()/(lgm[i]/lgm[i].sum()))
    r = pd.DataFrame(o, columns=gs).fillna(0.); return pd.concat([w[["season", "fixture", "was_home"]], r], axis=1)

def goals(ts):
    A, tr = G.design(ts); p = pd.read_parquet(L.S/"fpl_pm.parquet", columns=L.KEY+["position", "was_home", "threat", "creativity"]).drop_duplicates(L.KEY); p["was_home"] = p.was_home.astype(str).eq("True"); p = p[p.position.isin(OUT)]
    for c in ("threat", "creativity"):
        q = conceded(p.assign(g=p.position, v=p[c].astype(float))[["season", "fixture", "was_home", "g", "v"]]).melt(["season", "fixture", "was_home"], var_name="position", value_name="op_"+c); A = A.merge(q, on=["season", "fixture", "was_home", "position"], how="left")
    e = pd.read_csv(L.ROOT/"data/understat_clean/EPL_shots.csv", usecols=["season", "match_id", "player_id", "h_a", "shotType", "situation", "result", "xG"]); e = e[(e.season <= 2025) & (e.result != "OwnGoal") & (e.situation != "Penalty")]
    cw = pd.read_csv(L.ROOT/"data/crosswalk/player_match_crosswalk.csv", usecols=["season", "fixture", "element", "us_match_id", "us_player_id"]); cw = cw[cw.season <= "2025-26"].dropna()
    fx = cw.drop_duplicates("us_match_id")[["season", "fixture", "us_match_id"]]; e = e.drop(columns="season").merge(fx, left_on="match_id", right_on="us_match_id"); e["g"] = np.where(e.shotType == "Head", "head", "foot"); e["was_home"] = e.h_a == "h"
    A = A.merge(conceded(e.assign(v=e.xG)[["season", "fixture", "was_home", "g", "v"]]).rename(columns={"head": "op_head", "foot": "op_foot"}), on=["season", "fixture", "was_home"], how="left")
    y = e.assign(h=e.xG*(e.g == "head")).groupby(["match_id", "player_id"])[["h", "xG"]].sum().reset_index(); a = cw.merge(y, left_on=["us_match_id", "us_player_id"], right_on=["match_id", "player_id"], how="left").fillna({"h": 0, "xG": 0}); a = a[L.KEY+["h", "xG"]].drop_duplicates(L.KEY)
    A = A.merge(a, on=L.KEY, how="left"); x = A.sort_values(["code", "kickoff_time"]); day = ((x.kickoff_time-pd.Timestamp("2010-01-01")).dt.total_seconds()/86400).to_numpy()
    pre, _, _ = L.mod("b1", "analysis/01_build_scorer_assist_dataset.py").decayed_pre(x.code.to_numpy(np.int64), day, x[["h", "xG"]].fillna(0).to_numpy(float), 540.); q = pd.DataFrame(pre, index=x.index).groupby([x.code, x.season, x["round"]]).transform("first").sort_index()
    tr = A.season < ts; ph = A[tr].groupby("position")[["h", "xG"]].sum(); ph = A.position.map(ph.h/ph.xG).astype(float).fillna(.2); hs = (q[0]+2*ph)/(q[1]+2)
    A["ihead"] = np.log(hs*np.exp(A.op_head.fillna(0))+(1-hs)*np.exp(A.op_foot.fillna(0))); A[["op_threat", "op_creativity"]] = A[["op_threat", "op_creativity"]].fillna(0)
    te = A[(A.season == ts) & (A.started == 1) & (A.position != "GKP")]; out = []
    for comp, yv, E in (("goal_open", "tgt_np_goals", {"opp weakness by position": ["op_threat"], "headers x opp": ["ihead"]}), ("assist", "assists", {"opp weakness by position": ["op_creativity"]})):
        s = V.specs(V.Cfg())[comp]; T = A[tr & A[yv].notna()]; Y = te[yv].to_numpy(float)
        for n, add in {"base": [], **E}.items(): f = V.fit_glm(T, {**s, "x": s["x"]+add}); P = G.pred(f, te); out.append(pd.DataFrame({"comp": comp, "m": n, "season": ts, "fixture": te.fixture.to_numpy(), "element": te.element.to_numpy(), "p": P, "y": Y, "ll": Y*np.log(P)-P}))
    return pd.concat(out)

def bonus(ts):
    d = D.load(); d = d[(d.season >= "2018-19") & (d.season <= ts)].reset_index(drop=True); tr = d.season < ts; pri = V.priors(d[tr]); km = V.X13.estimate_k_full(pd.read_parquet(L.R/"split_half.parquet"), int(ts[:4])-1); F, _ = V.features(d, pri, km)
    a = d[d.started == 1]; B, fx = V.X13.bonus_rows(a, F); f = lambda c: a[c].to_numpy(float); FF = pd.concat([a[["log_lamf", "log_lama"]], F.loc[a.index, ["inf90", "cre90", "thr90"]]], axis=1); FF -= FF.mean()
    X = V.bonus_x(V.Cfg(), B, f("minutes"), f("red_cards"), f("penalties_missed"), f("own_goals"), list(FF.to_numpy().T)); isd = (a.position == "DEF").to_numpy(float); mf = a.position.isin(["MID", "FWD"]).to_numpy(float)
    lv = a.V_y[a.season < ts].groupby(a.position == "DEF").mean(); b = np.where(isd == 1, lv[True], lv[False]); mu = (np.log(a.V_r200.fillna(pd.Series(b, a.index)))-np.log((a.vn+b*450)/(a.vm+450))).to_numpy()
    vol = np.log(a.V_r200.fillna(pd.Series(b, a.index))/b).to_numpy(); r = a.D200_num/(a.D200_min/90+5); pd_ = np.log((a.D200_num+a.position.map({"DEF": 7., "MID": 8., "FWD": 5.}).fillna(1)*5)/(a.D200_min/90+5)).to_numpy()
    E = {"base": [], "def volume by position": [vol*isd, vol*mf], "match-up by position": [mu*isd, mu*mf], "player defcon rate by position": [pd_*isd, pd_*mf], "rate + match-up": [pd_*isd, pd_*mf, mu*isd, mu*mf]}; t = (a.season < ts).to_numpy(); bps = f("bps")+np.random.default_rng(1).random(len(a))*1e-3; o = {}
    for n, c in E.items():
        Z = np.column_stack([X]+c); be, _ = V.X13.fit_pl(Z[t], fx[t], bps[t]); g = S46.pl_groups(Z[~t], fx[~t], bps[~t]); o[n] = S46.pl_ll(be, *g[:2])
    return {"season": ts, **{k: np.sum(v)-np.sum(o["base"]) for k, v in o.items()}}

if __name__ == "__main__":
    me = importlib.import_module(Path(__file__).stem); pd.set_option("display.width", 220)
    print(G.report(pd.concat(Parallel(6)(delayed(me.goals)(t) for t in L.DEV))).round(3).to_string(index=False), flush=True)
    b = pd.DataFrame(Parallel(5)(delayed(me.bonus)(t) for t in L.DEV[1:])).set_index("season").T; b["total"] = b.sum(axis=1); print("bonus ranking, log-likelihood gain"); print(b.round(1).to_string())
