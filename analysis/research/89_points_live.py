"""Full expected points (owned >= 1%) of v3 as it can be run live (88) against v2 with flags. live = squad features withheld to what is known live;
ci = 2025-26 rebuilt from the live sources. 89_points_live.py <season,...>"""
import sys,glob; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd
R=L.R; O=[]
for s in sys.argv[1].split(","):
    a=pd.read_parquet(R/f"tmf_{s}.parquet")[L.KEY+["round","own","has","v2_heur_s","v2_heur_u","nb_learn_s","nb_learn_u"]].merge(pd.read_parquet(R/f"tmL_{s}.parquet").drop(columns=["round","own","has","k"]),on=L.KEY,validate="1:1")
    w,o=[pd.concat([pd.read_parquet(q) for q in glob.glob(str(R/f"{n}_{s}_*.parquet"))]) for n in ("full_v2","full_v2_odds")]
    x=a.merge(w[L.KEY+["total_points","xp_start","xp_sub"]],on=L.KEY,validate="1:1").merge(o[L.KEY+["xp_start","xp_sub"]].rename(columns={"xp_start":"os","xp_sub":"ob"}),on=L.KEY,how="left"); O.append(x)
x=pd.concat(O,ignore_index=True); x=x[x.has]; x["os"],x["ob"]=x.os.fillna(x.xp_start),x.ob.fillna(x.xp_sub); x["v2"]=x.v2_heur_s*x.xp_start+x.v2_heur_u*x.xp_sub
C=["v2"]
for v in ("nb_learn","live_learn","ci_learn"):
    if v+"_s" in x and x[v+"_s"].notna().all(): x[v]=x[v+"_s"]*x.os+x[v+"_u"]*x.ob; C.append(v)
g=x.groupby(["season","round","element"],as_index=False).agg({**{c:"sum" for c in C},"total_points":"sum","own":"first"}); z=g[g.own>=.01]; print(sys.argv[1],len(z))
for c in C:
    m=L.metrics(z,c); q=L.boot(z,c,"v2",n=1000); print(f"{c:11s} RMSE {m['rmse']:.4f} Spearman {m['spear']:.4f} | MSE vs v2 {q[0]:+.4f} ({q[1]:+.4f},{q[2]:+.4f})")
