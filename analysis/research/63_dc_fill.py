"""Defensive counts for 2024-25 from the FPL-Core-Insights clone (git objects, read only); definitions checked on 2025-26 against FPL's own counts. -> data/research/dc_fill.parquet"""
import sys,io,subprocess,itertools; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd
C=L.ROOT/"data/raw/fpl_core_insights/repo"; show=lambda p:pd.read_csv(io.StringIO(subprocess.run(["git","-C",str(C),"show","origin/main:"+p],capture_output=True,text=True,encoding="utf8",check=True).stdout),low_memory=False)
K=["tackles_won","tackles","interceptions","recoveries","blocks","clearances","headed_clearances"]
def get(s):
    o=[]
    for g in range(1,39):
        p=f"data/2024-2025/playermatchstats/GW{g}/playermatchstats.csv" if s=="2024-25" else f"data/2025-2026/By Tournament/Premier League/GW{g}/playermatchstats.csv"
        o.append(show(p).assign(gw=g))
    x=pd.concat(o,ignore_index=True); x=x[x.match_id.astype(str).str.contains("prem")] if s=="2024-25" else x
    return x.drop_duplicates(["player_id","match_id"])
m=L.master("2025-26"); pm=pd.read_parquet(L.S/"fpl_pm.parquet",columns=["season","element","fixture","round","minutes","kickoff_time"])
out=[]
for s in ("2025-26","2024-25"):
    x=get(s); q=m[(m.season==s)&(m.minutes>0)]; mp="minutes_played"
    print(s,"source rows",len(x),"matches",x.match_id.nunique(),"FPL appearances",len(q), "missing share",x[K].isna().mean().round(3).to_dict())
    x=x[x[mp]>0]; e=x.groupby(["player_id","gw"]).size(); one=q.groupby(["element","round"]).size()
    a=x.rename(columns={"player_id":"element"}); a["n"]=a.groupby(["element","gw"]).cumcount(); q=q.sort_values("kickoff_time").copy(); q["n"]=q.groupby(["element","round"]).cumcount()
    a["gw"]=a.gw.astype(int); j=q.merge(a[["element","gw","n",mp]+K],left_on=["element","round","n"],right_on=["element","gw","n"],how="left",suffixes=("","_ci"))
    ok=j[mp].notna(); print(" matched",ok.mean().round(4),"minutes diff <=3:",((j[mp]-j.minutes).abs()<=3)[ok].mean().round(4),"corr minutes",np.corrcoef(j[mp][ok],j.minutes[ok])[0,1].round(3))
    j["ok"]=ok&((j[mp]-j.minutes).abs()<=10)
    j["cbi_ci"]=j.clearances+j.blocks+j.interceptions; j["tw"]=j.tackles_won; j["t_all"]=j.tackles_ci if "tackles_ci" in j else j.tackles; j["rec"]=j.recoveries_ci if "recoveries_ci" in j else j.recoveries
    j.to_parquet(L.R/f"dc_join_{s}.parquet")
    if s=="2025-26":
        z=j[j.ok&(j.position!="GKP")]
        for a_,b_ in (("cbi_ci","clearances_blocks_interceptions"),("t_all","tackles"),("tw","tackles"),("rec","recoveries")): print("  ",a_,"exact",(z[a_]==z[b_]).mean().round(4),"means",z[a_].mean().round(3),z[b_].mean().round(3),"corr",np.corrcoef(z[a_].fillna(0),z[b_])[0,1].round(4))
        for p in ("DEF","MID","FWD"):
            w=z[z.position==p]; t=10 if p=="DEF" else 12; f=w.clearances_blocks_interceptions+w.tackles+(0 if p=="DEF" else w.recoveries); g=w.cbi_ci+w.t_all+(0 if p=="DEF" else w.rec)
            print("  ",p,"hit rate FPL",(f>=t).mean().round(4),"source",(g>=t).mean().round(4),"same decision",((f>=t)==(g>=t)).mean().round(4))
    else:
        z=j[(j.position!="GKP")&(j.started==1)&j.ok]; print(z.groupby("position").apply(lambda w:pd.Series({"n":len(w),"y":(w.cbi_ci+w.t_all+(0 if w.name=="DEF" else w.rec)).mean(),"hit":((w.cbi_ci+w.t_all+(0 if w.name=="DEF" else w.rec))>=(10 if w.name=="DEF" else 12)).mean()})).round(3))
