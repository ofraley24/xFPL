"""Points MSE (players owned by 1% or more, gameweek totals) of availability variants with own-odds points: 97_points_eval.py <seasons> <file:variant,...>
file:variant e.g. lab_{s}_last:both ; first one is the reference."""
import sys,glob; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd
R=L.R
def base(s):
    w,o=[pd.concat([pd.read_parquet(q) for q in glob.glob(str(R/f"{n}_{s}_*.parquet"))]) for n in ("full_v2","full_v2_odds")]
    a=pd.read_parquet(R/f"tmf_{s}.parquet")[L.KEY+["round","own","has","v2_heur_s","v2_heur_u"]].merge(pd.read_parquet(R/f"tmL_{s}.parquet")[L.KEY+["live_learn_s","live_learn_u"]],on=L.KEY,validate="1:1")
    x=a.merge(w[L.KEY+["position","started","minutes","total_points","xp_start","xp_sub"]],on=L.KEY,validate="1:1").merge(o[L.KEY+["xp_start","xp_sub"]].rename(columns={"xp_start":"os","xp_sub":"ob"}),on=L.KEY,how="left"); x["os"],x["ob"]=x.os.fillna(x.xp_start),x.ob.fillna(x.xp_sub)
    x["E old v2"]=x.v2_heur_s*x.xp_start+x.v2_heur_u*x.xp_sub; x["E old v3"]=x.live_learn_s*x.os+x.live_learn_u*x.ob; return x
def totals(x):
    E=[c for c in x if c.startswith("E ")]; g=x.groupby(["season","round","element"],as_index=False).agg({**{c:"sum" for c in E},"total_points":"sum","own":"first","has":"first"}); return g[g.own>=.01],E
if __name__=="__main__":
    O=[]
    for s in sys.argv[1].split(","):
        x=base(s)
        for t in sys.argv[2].split(","):
            f,v=t.split(":"); q=pd.read_parquet(R/(f.replace("@",s)+".parquet"))[L.KEY+[v+"_s",v+"_u"]]; x=x.merge(q.rename(columns={v+"_s":"_s",v+"_u":"_u"}),on=L.KEY,validate="1:1"); x["E "+f.replace("lab_@_","")+" "+v]=x._s*x.os+x._u*x.ob; x=x.drop(columns=["_s","_u"])
        O.append(x)
    z,E=totals(pd.concat(O,ignore_index=True)); z=z[z.has]; b=E[1] ; print(len(z),"player-gameweeks; reference",b)
    for c in E:
        m=L.metrics(z,c); q=L.boot(z,c,b); e=((z[c]-z.total_points)**2-(z[b]-z.total_points)**2).groupby(z.season).mean(); print(f"{c[2:]:14s} RMSE {m['rmse']:.4f} MAE {m['mae']:.4f} rank {m['spear']:.4f} top10 {m['top10']:.3f} NDCG {m['ndcg']:.4f} | MSE {q[0]:+.4f} ({q[1]:+.4f},{q[2]:+.4f}) by season",e.round(3).tolist())
