"""51 redone fairly: live and v2 availability carried forward h gameweeks, BOTH recalibrated walk-forward by horizon (30's plan E)."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd
A=L.mod("a30","analysis/30_availability.py"); S=["2019-20","2020-21","2021-22","2022-23","2023-24","2024-25","2025-26"]; C=["p_none","p_start","p_sub"]
a=pd.read_parquet(L.R/"snap/avail.parquet"); a=a[a.season.isin(S)]; d=a[L.KEY+["code","round","minutes","started"]].assign(y=A.classes(a)); v=pd.concat([pd.read_parquet(L.R/f"avail2_{s}.parquet") for s in S]); v.columns=[{"none":C[0],"start":C[1],"sub":C[2]}.get(c,c) for c in v]
for h in range(1,9):
    r={}
    for n,p in (("live",a[L.KEY+C]),("v2",v[L.KEY+C])):
        P0=d.merge(p,on=L.KEY).drop_duplicates(["season","code","round"])[["season","code","round"]+C].rename(columns={"round":"r0"}); q=d.assign(r0=d["round"]-h+1).merge(P0,on=["season","code","r0"]); o=[]
        for t in S[1:]:
            te=q[q.season==t]; P=te[C].to_numpy() if h==1 else A.fit_recal(q[q.season<t]).predict_proba(A.recal_x(te)); o.append(pd.Series(-np.log(np.clip(P[np.arange(len(te)),te.y],1e-9,1)),index=te.season))
        r[n]=pd.concat(o)
    k=(r["v2"].groupby(level=0).mean()<r["live"].groupby(level=0).mean()); print(f"h={h} live {r['live'].mean():.4f} v2 {r['v2'].mean():.4f} diff {r['v2'].mean()-r['live'].mean():+.4f} seasons better {k.sum()}/6")
