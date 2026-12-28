"""86_goal_rates.py, keeping expected assists as well (same seeds, so its goals must match 86 exactly). Writes assists_*.parquet.
115_assist_rates.py <season> <first gw> <last gw> [model name]"""
import sys, importlib.util as u, pickle; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd
ts,a,b=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); name=sys.argv[4] if len(sys.argv)>4 else "v2"
s=u.spec_from_file_location("r40",Path(__file__).parent/"40_v2_run.py"); r=u.module_from_spec(s); s.loader.exec_module(r); V=r.V
F31=L.mod("f31","analysis/31_full_xp.py")
mt=L.R/f"minmodel_{ts}.pkl"
if a==0:   # fit and save the minutes ensembles once per season
    ap=r.data(ts); ap=ap[ap.season<ts]; ap=V.set_team_rates(ap,True); st=ap[ap.started==1]
    pickle.dump({"minutes":V.fit_minutes(st,ts,np.random.default_rng(V.X13.SEED+7*int(ts[:4])+10)),"sub_minutes":V.fit_sub_minutes(ap,ts)},open(mt,"wb")); sys.exit()
M=pickle.load(open(L.R/f"model_{name}_{ts}.pkl","rb")); M.update(pickle.load(open(mt,"rb"))); M["cfg"]=r.CF[name]
pool=pd.concat([pd.read_parquet(L.R/f"idx_{name}_{t}.parquet") for t in L.DEV if t<ts]) if ts>L.DEV[0] else None
if pool is not None: M["cal"]={"goal_open":V.X13.fit_calibration(pool,"ehat_goal_open","tgt_np_goals","spline"),"assist":V.X13.fit_calibration(pool,"ehat_assist","assists","spline")}
d=pd.read_parquet(L.R/"master_prep.parquet",filters=[("season","==",ts)]); d=d[d.universe&d["round"].between(a,b)]
e=pd.read_parquet(L.R/"extra.parquet",filters=[("season","==",ts)]); e=e[L.KEY+[c for c in e if c.startswith(("F90_","F365_","lam_"))]]
d=d.merge(e,on=L.KEY,how="left").reset_index(drop=True); d=r.odds(d,name) if name=="v2_odds" else d
out=d[L.KEY+["round","position","minutes","started","total_points"]].copy()
for tag,every in (("start",False),("sub",True)):
    S=F31.copies(d,every); te=S.drop(columns="fixture").rename(columns={"sim_fixture":"fixture"}); te["sub"]=(S.is_focal.to_numpy()&every).astype(float)
    q=V.predict_rows(M,te,np.random.default_rng(int(ts[:4])*100+a+(7 if every else 0)),J=10,R=25)
    q=pd.concat([S[["row","is_focal"]],q[["e_goals","e_assists","e_minutes"]]],axis=1); q=q[q.is_focal].set_index("row").sort_index(); assert len(q)==len(d) and q.index.is_unique
    out=out.join(q[["e_goals","e_assists","e_minutes"]].add_suffix("_"+tag))
out.to_parquet(L.R/f"assists_{name}_{ts}_{a:02d}.parquet"); print(ts,a,b,len(out))
