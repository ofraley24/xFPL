"""Extra deadline-as-of player features (no 2026-27): decayed FPL ICT / xG, ownership share and trend, transfers, market-lagged team rates."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, lib_team as T, numpy as np, pandas as pd
B1=L.mod("b1","analysis/01_build_scorer_assist_dataset.py")
d=L.master("2025-26")[L.KEY+["round","code","kickoff_time","deadline","was_home","minutes","selected","value","value_raw","position"]]
p=pd.read_parquet(L.S/"fpl_pm.parquet",columns=L.KEY+["kickoff_time","threat","creativity","influence","expected_goals","expected_assists","transfers_balance","goals_scored","assists","total_points"])
p["kickoff_time"]=pd.to_datetime(p.kickoff_time,utc=True).dt.tz_localize(None); p=p.sort_values("kickoff_time",ascending=False).drop_duplicates(L.KEY).drop(columns="kickoff_time")
d=d.merge(p,on=L.KEY,how="left",validate="1:1").sort_values(["code","kickoff_time","fixture"]).reset_index(drop=True)
hasx=(d.season>="2022-23").to_numpy()
tm=[d.season,d.fixture,d.was_home]
m=d.minutes.to_numpy(float)
C={"min":m}
for c in ("threat","creativity","influence"):
    v=d[c].fillna(0).to_numpy(float); C[c]=v; C["team_"+c]=d[c].fillna(0).groupby(tm).transform("sum").to_numpy()*m/90
for c in ("goals_scored","assists"): C[c]=d[c].to_numpy(float)
C["fmin_x"]=np.where(hasx,m,0)
for c in ("expected_goals","expected_assists"):
    v=np.where(hasx,d[c].fillna(0),0); C[c]=v; C["team_"+c]=pd.Series(v).groupby(tm).transform("sum").to_numpy()*m/90
X=np.column_stack(list(C.values())); day=((d.kickoff_time-pd.Timestamp("2010-01-01")).dt.total_seconds()/86400).to_numpy()
g=d.groupby(["code","season","round"],sort=False); later=(g.cumcount()>0).to_numpy(); tf=g.kickoff_time.transform("first")
out=d[L.KEY].copy()
for hl in (90.,365.):
    pre,_,_=B1.decayed_pre(d.code.to_numpy(np.int64),day,X,hl)
    f=.5**((d.kickoff_time-tf).dt.total_seconds()/86400/hl)
    for j,c in enumerate(C):
        s=pd.Series(pre[:,j]); fst=s.groupby([d.code,d.season,d["round"]]).transform("first")
        out[f"F{int(hl)}_{c}"]=np.where(later,fst*f,s)
gw=d.groupby(["code","season","round"],as_index=False).agg(selected=("selected","first"),value=("value","first"),tb=("transfers_balance","first"),element=("element","first"))
# `selected` (the player's previous-gameweek ownership) as a share of managers
tot=gw.groupby(["season","round"]).selected.transform("sum")/15
gw["own"]=gw.selected/tot
gs=gw.groupby(["code","season"])
gw["own_d3"]=np.log(gw.own+.002)-np.log(gs.own.shift(3)+.002)
gw["dval"]=np.log(gw.value/gs.value.transform("first"))
gw["dval4"]=np.log(gw.value/gs.value.shift(4))
gw["tb1"]=gs.tb.shift(1)/tot
gw[["own_d3","dval4","tb1"]]=gw[["own_d3","dval4","tb1"]].fillna(0)
out=out.assign(code=d.code,round=d["round"]).merge(gw[["code","season","round","own","own_d3","dval","dval4","tb1"]],on=["code","season","round"],how="left").drop(columns=["code","round"])
tmx=T.matches(); P=np.load(T.R/"team_preds.npz")
w=.25
tmx["lh"],tmx["la"]=[np.exp(w*np.log(P["pi"][:,s])+(1-w)*np.log(P["mk30"][:,s])) for s in (0,1)]
tmx=tmx[tmx.fixture.notna()]
ln=lambda a,b,h: pd.DataFrame({"season":tmx.season,"fixture":tmx.fixture.astype(int),"was_home":h,"lam_f":tmx[a],"lam_a":tmx[b],"odds_f":tmx["pre_h" if h else "pre_a"],"odds_a":tmx["pre_a" if h else "pre_h"]})
r=pd.concat([ln("lh","la",True),ln("la","lh",False)])
out=out.merge(d[L.KEY+["was_home"]],on=L.KEY).merge(r,on=["season","fixture","was_home"],how="left").drop(columns="was_home")
sc=pd.read_parquet(L.S/"scorer.parquet",columns=L.KEY+["L1080_npxg","L1080_np_shots","L1080_xa","L1080_team_np_on","L1080_team_shots_on","L1080_time"]+[f"L540_r_{x}" for x in ("gk","def","dm","mid","am","fw","sub")]+["L540_n_app"]).rename(columns={"L540_n_app":"rn"})
out=out.merge(sc,on=L.KEY,how="left")
print(out[["own","own_d3","dval","tb1","lam_f","F365_threat"]].describe().round(3)); out.to_parquet(L.R/"extra.parquet",index=False)
