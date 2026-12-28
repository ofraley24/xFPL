"""Full expected points (players owned >= 1%, flags applied) for each availability variant, with v2's points models and optionally this fixture's own odds."""
import sys,glob; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd
R=L.R; SE=sys.argv[1].split(","); O=[]
for s in SE:
    a=pd.read_parquet(R/f"tmf_{s}.parquet"); w=pd.concat([pd.read_parquet(q) for q in glob.glob(str(R/f"full_v2_{s}_*.parquet"))]); x=a.merge(w[L.KEY+["started","minutes","total_points","position","xp_start","xp_sub"]],on=L.KEY,validate="1:1"); 
    f=[q for q in glob.glob(str(R/f"full_v2_odds_{s}_*.parquet"))]
    if f: x=x.merge(pd.concat([pd.read_parquet(q) for q in f])[L.KEY+["xp_start","xp_sub"]].rename(columns={"xp_start":"os","xp_sub":"ob"}),on=L.KEY,how="left")
    O.append(x)
x=pd.concat(O,ignore_index=True); x=x[x.has]; V=[c[:-2] for c in x if c.endswith("_s")]
for v in V: x["E "+v]=x[v+"_s"]*x.xp_start+x[v+"_u"]*x.xp_sub
if "os" in x:
    x["os"],x["ob"]=x.os.fillna(x.xp_start),x.ob.fillna(x.xp_sub)
    for v in V: x["E "+v+"+odds"]=x[v+"_s"]*x.os+x[v+"_u"]*x.ob
g=x.groupby(["season","round","element"],as_index=False).agg({**{c:"sum" for c in x if c.startswith("E ")},"total_points":"sum","own":"first"}); z=g[g.own>=.01]
print(len(z),"player-gameweeks owned >= 1%")
b="E v2_heur"
for c in [c for c in z if c.startswith("E ")]:
    m=L.metrics(z,c); q=L.boot(z,c,b,n=1000); e=((z[c]-z.total_points)**2).groupby(z.season).mean()**.5-((z[b]-z.total_points)**2).groupby(z.season).mean()**.5
    print(f"{c[2:]:16s} RMSE {m['rmse']:.4f} MAE {m['mae']:.4f} Spearman {m['spear']:.4f} top10 {m['top10']:.3f} NDCG {m['ndcg']:.4f} | MSE vs v2 {q[0]:+.4f} ({q[1]:+.4f},{q[2]:+.4f}) seasons",e.round(4).tolist())
z.to_parquet(R/"points_tm.parquet",index=False)
