"""Defcon change inside the full points model, 2025-26 starters: v2 as confirmed against v2 + new defcon model (same seeds)."""
import sys,pickle; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd
V=L.mod("v2","analysis/48_xp_model_v2.py"); ts="2025-26"
c=pd.read_parquet(L.R/"dc_join_2024-25.parquet"); c=c[c.ok][L.KEY+["cbi_ci","t_all","rec"]]; f=pd.read_parquet(L.R/"dc_fbref.parquet"); f=f[f.season<"2024-25"][L.KEY+["cbi","Tkl_Tackles","Recov"]]
N=L.KEY+["cbi","tackles","recoveries"]; c.columns=N; f.columns=N; h=pd.concat([f,c]).drop_duplicates(L.KEY); h.to_parquet(L.ROOT/"data/models_v2/dc_history.parquet",index=False)
d=pd.read_parquet(L.R/"apps.parquet"); d=pd.concat([d,V.dc_features(d,h)],axis=1)
M=pickle.load(open(L.R/f"model_v2_{ts}.pkl","rb")); M["cfg"]=V.Cfg(); pool=pd.concat([pd.read_parquet(L.R/f"idx_v2_{t}.parquet") for t in L.DEV])
M["cal"]={"goal_open":V.X13.fit_calibration(pool,"ehat_goal_open","tgt_np_goals","spline"),"assist":V.X13.fit_calibration(pool,"ehat_assist","assists","spline")}
te=d[(d.season==ts)&(d.started==1)]; P=np.load(L.R/f"pmin_new_lam_{ts}.npy"); D=V.set_team_rates(d[d.season<ts],True); new=V.fit_dc(D,ts); print("new defcon fit",np.round(new["beta"],3),"se",np.round(np.sqrt(np.diag(new["cov"])),3),{k:round(v,2) for k,v in new["prior"].items()})
r={}
for n,h_,q in (("v2","h_old",M["dc"]),("v2_dc","h_new",new)):
    M["dc"]=q; z=V.predict_rows(M,te,np.random.default_rng(3025),P); r[n]=z.xp; r[h_]=z.e_dc
x=te[["season","round","fixture","position","total_points"]].assign(**r); x["hit"]=(te.dc_y>=np.where(te.position=="DEF",10,12)).astype(int)
old=pd.read_parquet(L.R/f"part_v2_{ts}.parquet"); print("rerun of v2 vs confirmed run: max |dxP|",np.abs(x.v2.to_numpy()-old.xp.to_numpy()).max().round(4))
print(pd.DataFrame({k:L.metrics(x,k) for k in ("v2","v2_dc")}).T.round(4).to_string()); b=L.boot(x,"v2_dc","v2"); print("dMSE v2_dc - v2 %+.4f (%+.4f to %+.4f)"%tuple(b))
for p,g in x[x.position!="GKP"].groupby("position"):
    e=lambda k:-np.where(g.hit==1,np.log(g[k].clip(1e-3)),np.log1p(-g[k].clip(0,.999))).mean()
    print(p,"hits actual/predicted: old %.3f new %.3f; hit log loss: old %.4f new %.4f"%(g.hit.mean()/g.h_old.mean(),g.hit.mean()/g.h_new.mean(),e("h_old"),e("h_new")))
