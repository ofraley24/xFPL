"""Where might prices help? Players with little league history, and overall, with weights fixed in advance (0.3). 85_props_groups.py <season>"""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd
ts=sys.argv[1]; x=pd.read_parquet(L.R/f"props_{ts}.parquet"); x=x[(x.season==ts)&(x.started==1)&(x.position!="GKP")].merge(L.master("2025-26")[L.KEY+["L540_time"]],on=L.KEY,how="left"); rng=np.random.default_rng(1); x["h"]=np.where(x.L540_time.fillna(0)<450,"little history (<450 min)","more history")
print(ts,"priced share of starters",x.lr_g.notna().mean().round(3),"| rank correlation of price and model",x[["lr_g","e_goals"]].corr("spearman").iloc[0,1].round(3))
for y,e,lr in (("goals_scored","e_goals","lr_g"),("assists","e_assists","lr_a")):
    z=x[x[lr].notna()&x[e].notna()].copy(); z["mk"]=np.exp(z[lr]); z["bl"]=np.exp(.7*np.log(z[e].clip(lower=1e-3))+.3*z[lr])
    for c in (e,"mk","bl"): z[c+"_"]=z[c]*z[y].sum()/z[c].sum()
    z["d"]=z[y]*np.log(z.bl_/z[e+"_"])-(z.bl_-z[e+"_"])
    for h,g in [("all",z),*z.groupby("h")]:
        d=g.groupby("round").d.sum().to_numpy(); v=d[rng.integers(0,len(d),(4000,len(d)))].sum(1); print(f"  {y:13s}{h:27s} n {len(g):5d} actual {g[y].sum():4.0f} model {g[e+'_'].sum():6.1f} market {g.mk_.sum():6.1f} | blend gain {d.sum():+.1f} nats ({np.percentile(v,2.5):+.1f}, {np.percentile(v,97.5):+.1f})")
