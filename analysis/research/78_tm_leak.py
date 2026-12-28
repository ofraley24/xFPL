"""Delete every line-up, appearance, manager and valuation dated on/after a deadline's day; that gameweek's squad features must not change."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd
src=(Path(__file__).parent/"73_tm_features.py").read_text(encoding="utf8").replace("Path(__file__).parent","Path(r'%s')"%Path(__file__).parent); m=L.master("2025-26")
for s,r in (("2021-22",15),("2023-24",20),("2024-25",30)):
    dl=m[(m.season==s)&(m["round"]==r)].deadline.iloc[0]; D=dl.normalize()
    for nb in (0,1):
        t=src.replace('l=l.merge(G[["game_id","date"','l=l.merge(G[G.date<pd.Timestamp("%s")][["game_id","date"'%D.date()).replace(".dropna().sort_values(\"date\")",".dropna().query('date<@CUTD').sort_values('date')").replace('V=V.sort_values("date")','V=V[V.date<CUTD].sort_values("date")')
        t=t.replace('d=d.merge(fx[["season","fixture","home_club_id"','d=d[(d.season=="%s")&(d["round"]==%d)]; d=d.merge(fx[["season","fixture","home_club_id"'%(s,r)).split("d.drop(columns=[\"home_club_id\"")[0]
        # club matches after the deadline keep only their dates (the fixture list), never a recorded line-up
        g={"CUTD":D}; sys.argv=["x","nb"] if nb else ["x"]; exec(compile(t,"f","exec"),g); a=g["d"]; b=pd.read_parquet(L.R/("tm_features_nb.parquet" if nb else "tm_features.parquet")); b=a[L.KEY].merge(b,on=L.KEY,how="left"); c=[k for k in b if k.startswith("t_")]
        A,B=a[c].astype(float).to_numpy(),b[c].astype(float).to_numpy(); bad=~np.isclose(A,B,equal_nan=True); print(s,r,"nb" if nb else "full",len(a),"rows",len(c),"features; changed:",[c[i] for i in np.flatnonzero(bad.any(0))])
