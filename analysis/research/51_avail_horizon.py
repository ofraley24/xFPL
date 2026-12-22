"""Availability at horizons 0..7 (dev only): the forecast made at deadline t, carried forward unchanged to gameweek t+h."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd
S=["2019-20","2020-21","2021-22","2022-23","2023-24","2024-25"]
live=pd.read_parquet(L.R/"snap/avail.parquet"); print(list(live.columns))
v=pd.concat([pd.read_parquet(L.R/f"avail2_{s}.parquet") for s in S])
m=pd.concat([L.master(s)[lambda d:d.season==s] for s in S])[L.KEY+["code","started","minutes","round"]]
m=m.loc[:,~m.columns.duplicated()]
pl=[c for c in ("p_none","p_start","p_sub") if c in live] or ["none","start","sub"]
d=m.merge(v,on=L.KEY).merge(live[L.KEY+pl].rename(columns=dict(zip(pl,["ln","ls","lb"]))),on=L.KEY)
d["y"]=np.where(d.started==1,1,np.where(d.minutes>0,2,0)); print(len(m),len(d))
P0=d.drop_duplicates(["season","code","round"])[["season","code","round","none","start","sub","ln","ls","lb"]]
for h in range(8):
    q=d[["season","code","round","y"]].assign(r0=lambda x:x["round"]-h).merge(P0.rename(columns={"round":"r0"}),on=["season","code","r0"])
    f=lambda c:-np.log(np.clip(q[c].to_numpy()[np.arange(len(q)),q.y],1e-6,1))
    a,b=f(["ln","ls","lb"]),f(["none","start","sub"]); s=pd.Series(b-a).groupby(q.season.to_numpy()).mean()
    print(f"h={h} n={len(q)} live {a.mean():.4f} v2 {b.mean():.4f} diff {(b-a).mean():+.4f} seasons better {(s<0).sum()}/6")
