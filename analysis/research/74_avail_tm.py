"""Availability with Transfermarkt squad features: 74_avail_tm.py <season> <set,...>. Same three-model average as 33_avail_tune."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import re, lib_player as L, numpy as np, pandas as pd
src=(Path(__file__).parent/"33_avail_tune.py").read_text(encoding="utf8").split("p1=G(X1")[0]     # identical inputs, folds and learner
exec(compile(src.replace("Path(__file__).parent","Path(r'%s')"%Path(__file__).parent),"a33","exec"))
T=pd.read_parquet(L.R/"tm_features.parquet"); T=d[L.KEY].merge(T,on=L.KEY,how="left",validate="1:1"); c=[k for k in T if k.startswith("t_")]
SETS={"bench":["t_sq2","t_sq5","t_sq12","t_sq_pl1","t_sq_pl2","t_out_run","t_sq_l1","t_sq_l2","t_sq_l3"],
 "cups":["t_st2","t_st5","t_st12","t_st_l1","t_st_l2","t_st_l3","t_mp_l1","t_mp_l2","t_mp_l3","t_mid","t_mid_st","t_mid_sq","t_mid_mp","t_mp5","t_mp9","t_mp16","t_mp30","t_club_n9","t_next_cup","t_next_eur","t_rest"],
 "depth":[k for k in c if k.endswith(("_fp","_sp"))],"value":["t_lmv","t_dmv","t_mvshare","t_age","t_mvr_fp","t_mvr_sp"],"own":["t_own_st","t_own_last","t_own_played","t_n_club","t_mgr_n"]}
SETS["all"]=c
def go(X): return (G(X,2,350,.035,10,300,10)+G(X,3,250,.05,8,400,20)+G(X,1,220,.05,16,200,5))/3
o1=(d.own>=.01).to_numpy()[te]; yy=y[te]
def rep(P): l=-np.log(np.clip(P[np.arange(len(yy)),yy],1e-6,1)); return l.mean(),l[o1].mean()
res={}
for nm in ["base"]+sys.argv[2].split(","):
    f=[k for s in nm.split("+") for k in SETS.get(s,[])]; X=X2 if nm=="base" else pd.concat([X2,T[list(dict.fromkeys(f))].astype(float)],axis=1)
    P=go(X); res[nm]=rep(P); q=d.loc[te,L.KEY].reset_index(drop=True); q[["none","start","sub"]]=P; q.to_parquet(L.R/f"tm_av_{nm}_{ts}.parquet")
print(ts,{k:(round(a,4),round(b,4)) for k,(a,b) in res.items()},flush=True)
