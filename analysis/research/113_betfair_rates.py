"""RESEARCH. Expected goals of the actual starters under several team-goal inputs, same random numbers. 113_betfair_rates.py <season>  (to 2024-25; steps 1-2 of
docs/BETFAIR_PLAN.md). Writes data/research/betfair/rates_<season>.parquet: g_<input> expected goals, pen_<input> expected penalty goals (point estimate), m_<input> minutes."""
import sys,pickle; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent)); import lib_player as L, lib_team as T, numpy as np, pandas as pd
ts=sys.argv[1]; assert ts<="2024-25","later seasons are locked until step 3"; R=L.R; V=L.mod("v2","analysis/48_xp_model_v2.py"); X13=V.X13
M=pickle.load(open(R/f"model_v2_odds_{ts}.pkl","rb")); M.update(pickle.load(open(R/f"minmodel_{ts}.pkl","rb"))); M["cfg"]=V.Cfg()
pool=pd.concat([pd.read_parquet(R/f"idx_v2_odds_{t}.parquet") for t in L.DEV if t<ts]); M["cal"]={"goal_open":V.X13.fit_calibration(pool,"ehat_goal_open","tgt_np_goals","spline"),"assist":V.X13.fit_calibration(pool,"ehat_assist","assists","spline")}
d=pd.read_parquet(R/"apps.parquet",filters=[("season","==",ts)]); d=d[d.started==1].drop(columns=["lam_f","lam_a","odds_f","odds_a"],errors="ignore").reset_index(drop=True)
m=T.matches(); m=m[(m.season==ts)&m.fixture.notna()].astype({"fixture":int}); q={"pre":m[["fixture","pre_h","pre_a"]],"close":m[["fixture","close_h","close_a"]]}
if ts=="2024-25": b=pd.read_parquet(R/"betfair/match_prices.parquet"); q["bf30"]=b[(b.season==ts)&(b.cut==30)][["fixture","lam_h","lam_a"]]
d["home_"]=d.was_home.astype(bool); out=d[L.KEY+["round","position","home_","minutes","goals_scored"]].copy()
for k,o in q.items():
    o=o.set_axis(["fixture","h","a"],axis=1); z=d[["fixture"]].merge(o,on="fixture",how="left",validate="m:1"); te=d.assign(lam_f=np.where(d.home_,z.h,z.a),lam_a=np.where(d.home_,z.a,z.h)); assert te.lam_f.notna().all()
    P=V.minutes_probs(M,V.set_team_rates(te,True).assign(sub=0.)); r=V.predict_rows(M,te,np.random.default_rng(7),P,J=60,R=8)
    t2=V.set_team_rates(te,True).assign(sub=0.,const=1.); X=pd.concat([t2,V.features(t2,M["pri"],M["kmap"])[0]],axis=1); X=X.loc[:,~X.columns.duplicated()]; mb=np.array([0.]+[v.mean() if len(v) else 1. for v in (M["vals"][j] for j in range(1,V.K))])
    out[f"lam_{k}"],out[f"g_{k}"],out[f"m_{k}"]=te.lam_f,r.e_goals,r.e_minutes; out[f"pen_{k}"]=X13.expected_hat(M["fits"]["pen_att"],X,P.mean(0),mb)*M["conv_ab"][0]/sum(M["conv_ab"])
    if k=="pre": out["log_fr_pen"]=X.log_fr_pen
out=out.rename(columns={"home_":"home"}); out.to_parquet(R/f"betfair/rates_{ts}.parquet",index=False); print(ts,len(out),out[[c for c in out if c[:2] in("g_","m_") or c[:4] in("pen_","lam_")]].mean().round(3).to_dict())
