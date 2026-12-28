"""Freeze the v3 availability design matrix once (v2 inputs + squad features available live), so variants can be compared quickly -> data/research/av_design.parquet"""
import sys; from pathlib import Path; H=Path(__file__).parent; sys.path.insert(0,str(H)); sys.argv=["x","2025-26"]
import lib_player as L, numpy as np, pandas as pd
src=(H/"33_avail_tune.py").read_text(encoding="utf8").split("p1=G(X1")[0]; exec(compile(src.replace("Path(__file__).parent","Path(r'%s')"%H),"a33","exec"))
T=pd.concat([pd.read_parquet(f) for f in sorted((L.ROOT/"data/models_v3").glob("squad_train_*.parquet"))]); T=d[L.KEY].merge(T,on=L.KEY,how="left",validate="1:1")
o=pd.concat([d[L.KEY+["code","round","was_home","position","kickoff_time","own","universe","total_points","minutes","started"]],X2.astype("float32").add_prefix("b_"),T[[c for c in T if c.startswith("t_")]].astype("float32"),T[["fp"]]],axis=1); o["y"]=y
o.to_parquet(L.R/"av_design.parquet",index=False); print(o.shape,[c for c in o if c[:2] in ("b_","t_")])
