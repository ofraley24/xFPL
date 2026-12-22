"""Starters backtest of v2 configurations. Usage: 40_v2_run.py <name> [2025-26]   (folds in parallel; calibration is a second pass)"""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd
from dataclasses import replace
from joblib import Parallel, delayed
V=L.mod("v2","analysis/48_xp_model_v2.py")
off=V.Cfg(sub=False,ict=False,bonus=False,mins=False,lam=False)
CF={"old":off,"v2":V.Cfg(),"v2_odds":V.Cfg(),"v2_nolam":V.Cfg(lam=False),"only_sub":replace(off,sub=True),"only_ict":replace(off,ict=True),"only_bonus":replace(off,bonus=True),"only_mins":replace(off,mins=True),"only_lam":replace(off,lam=True)}
OUTC=["season","round","position","minutes","total_points","goals_scored","assists","tgt_np_goals","bonus","clean_sheets","saves","yellow_cards","value"]
def data(maxs):   # appearances only (no fit uses zero-minute rows); small enough for several processes
    return pd.read_parquet(L.R/"apps.parquet",filters=[("season","<=",maxs)]).reset_index(drop=True)
def odds(d,name):   # ceiling: this fixture's own pre-match odds instead of ratings built from past matches
    if name=="v2_odds":
        o=pd.read_parquet(L.R/"extra.parquet",columns=L.KEY+["odds_f","odds_a"]); d=d.merge(o,on=L.KEY,how="left"); d["lam_f"],d["lam_a"]=d.odds_f,d.odds_a
    return d
def fit(ts,maxs,name):
    cfg=CF[name]
    "Fit the fold and return the point-estimate calibration index (no simulation needed)."
    import pickle
    f=L.R/f"pmin_{'new' if cfg.mins else 'old'}{'_lam' if cfg.lam else ''}_{ts}.npy"
    d=odds(data(ts),name); te=d[(d.season==ts)&(d.started==1)]
    M=V.fit_season(d,ts,pd.read_parquet(L.R/"split_half.parquet"),cfg,None,minutes=not f.exists())
    if not f.exists(): np.save(f,V.minutes_probs(M,V.set_team_rates(te,cfg.lam).assign(sub=0.)))
    P=np.load(f); r=V.predict_rows(M,te,np.random.default_rng(0),P,J=2,R=1)
    M["minutes"]=M["cfg"]=None; pickle.dump(M,open(L.R/f"model_{name}_{ts}.pkl","wb"))
    return pd.concat([te[["fixture","element"]+OUTC],r[["ehat_goal_open","ehat_assist"]]],axis=1)
def fold(ts,pool,maxs,name):
    cfg=CF[name]
    import pickle
    M=pickle.load(open(L.R/f"model_{name}_{ts}.pkl","rb")); M["cfg"]=cfg; p=pool[pool.season<ts]
    if len(p): M["cal"]={"goal_open":V.X13.fit_calibration(p,"ehat_goal_open","tgt_np_goals","spline"),"assist":V.X13.fit_calibration(p,"ehat_assist","assists","spline")}
    d=odds(data(ts),name); te=d[(d.season==ts)&(d.started==1)]
    P=np.load(L.R/f"pmin_{'new' if cfg.mins else 'old'}{'_lam' if cfg.lam else ''}_{ts}.npy")
    r=V.predict_rows(M,te,np.random.default_rng(1000+int(ts[:4])),P)
    return pd.concat([te[["fixture","element"]+OUTC],r],axis=1)
if __name__=="__main__":
    # stages: fit <name> <season> | pred <name> <season> | merge <name>; `all <names...>` runs them as separate processes
    st,name=sys.argv[1:3]
    if st=="fit": fit(sys.argv[3],sys.argv[3],name).to_parquet(L.R/f"idx_{name}_{sys.argv[3]}.parquet")
    elif st=="pred":
        ts=sys.argv[3]; pool=pd.concat([pd.read_parquet(L.R/f"idx_{name}_{t}.parquet") for t in L.DEV if t<=ts])
        fold(ts,pool,ts,name).to_parquet(L.R/f"part_{name}_{ts}.parquet")
    elif st=="merge":
        b=pd.concat([pd.read_parquet(L.R/f"part_{name}_{t}.parquet") for t in L.DEV]); b.to_parquet(L.R/f"run_{name}.parquet")
        print(f"{name:12s}",{k:round(v,4) for k,v in L.metrics(b,"xp").items()},flush=True)
    else:
        import subprocess; from concurrent.futures import ThreadPoolExecutor
        go=lambda a: subprocess.run([sys.executable,__file__,*a],check=True)
        with ThreadPoolExecutor(6) as ex:
            for s_ in ("fit","pred"): list(ex.map(go,[(s_,n,t) for n in sys.argv[2:] for t in L.DEV]))
            list(ex.map(go,[("merge",n) for n in sys.argv[2:]]))
