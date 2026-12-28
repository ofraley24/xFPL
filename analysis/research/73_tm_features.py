"""Deadline-as-of squad features from Transfermarkt line-ups in ALL competitions (matches dated before the deadline's day)."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd
R=L.R; fx=pd.read_parquet(R/"tm_fixture_xw.parquet"); G=pd.read_parquet(R/"tm_games.parquet"); xw=pd.read_parquet(R/"tm_player_xw.parquet")
l=pd.read_parquet(R/"tm_lineups.parquet",columns=["game_id","player_id","club_id","type","position"]).drop_duplicates(["game_id","player_id"])
a=pd.read_parquet(R/"tm_apps.parquet",columns=["game_id","player_id","minutes_played"]).drop_duplicates(["game_id","player_id"])
l=l.merge(a,on=["game_id","player_id"],how="left"); l["mp"]=l.minutes_played.fillna(0).astype(float); l["st"]=(l.type=="starting_lineup").astype(float)
l=l.merge(G[["game_id","date","competition_id","home_club_id","away_club_id"]],on="game_id"); l["comp"]=np.where(l.competition_id=="GB1",0,1)
FP={"Goalkeeper":"GK","Centre-Back":"CB","Left-Back":"FB","Right-Back":"FB","Defensive Midfield":"DM","Central Midfield":"CM","Attacking Midfield":"AM","Left Midfield":"W","Right Midfield":"W","Left Winger":"W","Right Winger":"W","Second Striker":"CF","Centre-Forward":"CF"}
SIDE={"Left-Back":"LB","Right-Back":"RB","Left Midfield":"LW","Left Winger":"LW","Right Midfield":"RW","Right Winger":"RW"}
l["fp"]=l.position.map(FP); l["sp"]=l.position.map(SIDE).fillna(l.fp)
NB=len(sys.argv)>1 and sys.argv[1]=="nb"
if NB: l=l[(l.st==1)|(l.mp>0)]
l=l.sort_values(["date","game_id"])
have=l.groupby(["game_id","club_id"]).st.sum(); have=have[have==11].index
# every match a club played, with and without a recorded line-up
C=pd.concat([G[["game_id","date","competition_id","home_club_id"]].rename(columns={"home_club_id":"club"}),G[["game_id","date","competition_id","away_club_id"]].rename(columns={"away_club_id":"club"})]).sort_values(["date","game_id"])
ok=pd.MultiIndex.from_frame(C[["game_id","club"]]).isin(have); C["rec"]=ok
mg=pd.concat([G[["date","home_club_id","home_club_manager_name"]].set_axis(["date","club","mgr"],axis=1),G[["date","away_club_id","away_club_manager_name"]].set_axis(["date","club","mgr"],axis=1)]).dropna().sort_values("date")
CG={k:v for k,v in C.groupby("club")}; MG={k:v for k,v in mg.groupby("club")}
LG={k:v for k,v in l.groupby("club_id")}
PL={k:(v.date.to_numpy(),v.st.to_numpy(),v.mp.to_numpy(),v.club_id.to_numpy(),v.fp.to_numpy(object),v.sp.to_numpy(object)) for k,v in l[l.player_id.isin(xw.player_id)].groupby("player_id")}
V=pd.read_parquet(R/"tm_player_valuations.parquet",columns=["player_id","date","market_value_in_eur"]); V["date"]=pd.to_datetime(V.date); V=V.sort_values("date"); VL={k:(v.date.to_numpy(),v.market_value_in_eur.to_numpy(float)) for k,v in V.groupby("player_id")}
P=pd.read_parquet(R/"tm_players.parquet").set_index("player_id"); dob=pd.to_datetime(P.date_of_birth); psub=P.sub_position.map(FP)
d=L.master("2025-26")[["season","fixture","element","code","was_home","round","deadline","kickoff_time"]]
d=d.merge(fx[["season","fixture","home_club_id","away_club_id"]],on=["season","fixture"]).merge(xw[["code","player_id"]],on="code",how="left")
d["club"]=np.where(d.was_home.astype(bool),d.home_club_id,d.away_club_id); out=[]
D1=np.timedelta64(1,"D")
for (s,f,h),x in d.groupby(["season","fixture","was_home"]):
    dl=np.datetime64(x.deadline.iloc[0],"D"); ko=np.datetime64(x.kickoff_time.iloc[0],"D"); club=x.club.iloc[0]
    c=CG[club]; cd=c.date.to_numpy(); past=c[(cd<dl)&(cd>=dl-np.timedelta64(400,"D"))]; rec=past[past.rec].tail(30); n=len(rec)
    fut=c[(cd>ko)&(cd<=ko+np.timedelta64(5,"D"))&(c.competition_id!="GB1")]; pm=past[past.competition_id!="GB1"]
    gi={g:i for i,g in enumerate(rec.game_id)}; q=LG[club]; q=q[q.game_id.isin(gi)]
    ids=x.player_id.to_numpy(); u={p:i for i,p in enumerate(ids) if p==p}
    S=np.zeros((len(x),n)); B=np.zeros((len(x),n)); M=np.zeros((len(x),n)); 
    qq=q[q.player_id.isin(u)]; r=qq.player_id.map(u).to_numpy(int); k=qq.game_id.map(gi).to_numpy(int); S[r,k]=qq.st; B[r,k]=1; M[r,k]=qq.mp
    o=pd.DataFrame(index=x.index); isl=(rec.competition_id=="GB1").to_numpy(); rd=rec.date.to_numpy()
    for hl in (2,5,12):
        w=.5**(np.arange(n)[::-1]/hl); o[f"t_st{hl}"]=S@w/(w.sum()+.3) if n else 0; o[f"t_sq{hl}"]=B@w/(w.sum()+.3) if n else 0
    for j in (1,2,3): 
        for nm,Z in (("st",S),("sq",B),("mp",M)): o[f"t_{nm}_l{j}"]=Z[:,-j] if n>=j else np.nan
    o["t_ngame"]=n; lp=np.flatnonzero(isl); ln=np.flatnonzero(~isl)
    o["t_sq_pl1"]=B[:,lp[-1]] if len(lp) else np.nan; o["t_sq_pl2"]=B[:,lp[-2]] if len(lp)>1 else np.nan
    # last cup / European match if it came after the last league match (midweek)
    mid=len(ln)>0 and (len(lp)==0 or ln[-1]>lp[-1]); o["t_mid"]=float(mid); o["t_mid_st"]=S[:,ln[-1]] if mid else np.nan; o["t_mid_sq"]=B[:,ln[-1]] if mid else np.nan; o["t_mid_mp"]=M[:,ln[-1]] if mid else np.nan
    out_run=np.array([n if not b.any() else n-1-np.flatnonzero(b)[-1] for b in B]) if n else np.zeros(len(x)); o["t_out_run"]=out_run
    age=(dl-rd)/D1 if n else np.zeros(0)
    for z in (5,9,16,30): o[f"t_mp{z}"]=M[:,age<=z].sum(1) if n else 0
    o["t_club_n9"]=((dl-past.date.to_numpy())/D1<=9).sum(); o["t_next_cup"]=float(len(fut)); o["t_next_eur"]=float(fut.competition_id.isin(["CL","EL","UCOL"]).sum())
    o["t_rest"]=(ko-past.date.to_numpy()[-1])/D1 if len(past) else np.nan
    m=MG.get(club); m=m[m.date.to_numpy()<dl]; nmgr=0
    if len(m): last=m.mgr.iloc[-1]; nmgr=int((m.mgr.to_numpy()[::-1]!=last).argmax()) if (m.mgr!=last).any() else len(m)
    o["t_mgr_n"]=min(nmgr,60)
    # own record at any club, value, age, fine position
    R_=[]
    for p in ids:
        z=PL.get(p); row=[np.nan]*8+[None,None]
        if z is not None:
            i=np.searchsorted(z[0],dl)
            if i:
                a0=max(0,i-12); w=.5**(np.arange(i-a0)[::-1]/4); row[0]=(z[1][a0:i]*w).sum()/w.sum(); row[1]=min((dl-z[0][i-1])/D1,400); mp=np.flatnonzero(z[2][a0:i]>0); row[2]=(dl-z[0][a0+mp[-1]])/D1 if len(mp) else 400
                row[3]=(z[3][max(0,i-40):i]==club).sum()
                tp=pd.Series(z[4][max(0,i-15):i]).dropna(); ts=pd.Series(z[5][max(0,i-15):i]).dropna(); row[8]=tp.mode()[0] if len(tp) else None; row[9]=ts.mode()[0] if len(ts) else None
        v=VL.get(p)
        if v is not None:
            i=np.searchsorted(v[0],dl); 
            if i: row[4]=v[1][i-1]; i2=np.searchsorted(v[0],dl-np.timedelta64(365,"D")); row[5]=np.log(v[1][i-1]/v[1][i2-1]) if i2 and v[1][i2-1]>0 and v[1][i-1]>0 else np.nan
        if p==p and p in dob.index and pd.notna(dob[p]): row[6]=(dl-np.datetime64(dob[p]))/D1/365.25
        if row[8] is None and p==p and p in psub.index: row[8]=psub[p]; row[9]=psub[p]
        R_.append(row)
    R_=pd.DataFrame(R_,index=x.index,columns=["t_own_st","t_own_last","t_own_played","t_n_club","mv","t_dmv","t_age","_","fp","sp"]).drop(columns="_"); o=o.join(R_)
    o["t_lmv"]=np.log1p(o.mv.astype(float)/1e5)
    for g_ in ("fp","sp"):   # depth chart at the player's own position
        y=o[g_].fillna("?"); act=(o.t_sq5>.15)|(o.t_own_last<40)&(o.t_n_club>0)
        o[f"t_rk_{g_}"]=o.t_st5.groupby(y).rank(ascending=False,method="average"); o[f"t_sum_{g_}"]=o.t_st5.groupby(y).transform("sum")-o.t_st5
        o[f"t_mvr_{g_}"]=o.mv.astype(float).where(act).groupby(y).rank(ascending=False); o[f"t_nact_{g_}"]=act.astype(float).groupby(y).transform("sum")
    o["t_mvshare"]=o.mv.astype(float)/o.mv.astype(float).nlargest(18).mean()
    out.append(o)
o=pd.concat(out); d=d.join(o); d["t_known"]=d.player_id.notna().astype(float)
d.drop(columns=["home_club_id","away_club_id","kickoff_time","deadline"]).to_parquet(R/("tm_features_nb.parquet" if NB else "tm_features.parquet"),index=False); print(d.shape); print(d.groupby("season")[["t_known","t_sq_pl1","t_mid","t_next_cup","t_lmv","t_age"]].mean().round(3))
