"""Tensors for a squad network: every club match with a recorded line-up in ~60 competitions (Transfermarkt-derived CC0 data, to June 2026).
Candidates: players who appeared for the club in its last 16 recorded matches. Inputs only from matches before the match day (EPL: before the FPL deadline's day).
No bench information is used, because none is available live. -> data/research/squad_net.npz"""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd
D=L.ROOT/"data/raw/transfermarkt_datasets"; K,C=16,36
g=pd.read_csv(D/"games.csv.gz",usecols=["game_id","competition_id","season","date","home_club_id","away_club_id","competition_type"],parse_dates=["date"]); g=g[g.date<"2026-07-01"]
g["ct"]=np.select([g.competition_type=="domestic_league",g.competition_type=="domestic_cup",g.competition_id.isin(["CL","EL","UCOL"])],[0,1,2],3); g=g[~g.competition_type.eq("national_team_competition")]
fx=pd.read_parquet(L.R/"tm_fixture_xw.parquet"); m=L.master("2025-26")[["season","fixture","deadline","round"]].drop_duplicates(["season","fixture"]); fx=fx.drop(columns=[c for c in ("deadline","round") if c in fx]).merge(m,on=["season","fixture"]); dl=fx.set_index("game_id").deadline.dt.normalize()
g["cut"]=g.game_id.map(dl).fillna(g.date); g["cut"]=np.minimum(g.cut.to_numpy(),g.date.to_numpy())
l=pd.read_csv(D/"game_lineups.csv.gz",usecols=["game_id","player_id","club_id","type","position"]).drop_duplicates(["game_id","player_id"]); a=pd.read_csv(D/"appearances.csv.gz",usecols=["game_id","player_id","minutes_played"]).drop_duplicates(["game_id","player_id"])
l["st"]=l.type.eq("starting_lineup"); l=l[l.game_id.isin(g.game_id)]; n=l.groupby(["game_id","club_id"]).st.sum(); ok=set(n[n==11].index); l=l.merge(a,on=["game_id","player_id"],how="left")
hasa=set(a.game_id); l["mp"]=np.where(l.game_id.isin(hasa),l.minutes_played.fillna(0),np.where(l.st,80,0)); l=l[l.st|(l.mp>0)]
PO={"Goalkeeper":1,"Centre-Back":2,"Left-Back":3,"Right-Back":4,"Defensive Midfield":5,"Central Midfield":6,"Attacking Midfield":7,"Left Midfield":8,"Right Midfield":9,"Left Winger":8,"Right Winger":9,"Second Striker":10,"Centre-Forward":10}; l["po"]=l.position.map(PO).fillna(0).astype("int8")
c=pd.concat([g[["game_id","date","cut","season","competition_id","ct","home_club_id"]].rename(columns={"home_club_id":"club"}).assign(h=1),g[["game_id","date","cut","season","competition_id","ct","away_club_id"]].rename(columns={"away_club_id":"club"}).assign(h=0)]).sort_values(["club","date","game_id"])
lg={k:v for k,v in l.groupby("club_id")}; X,S,T,G,Y,PID,META=[],[],[],[],[],[],[]
day=lambda x:x.to_numpy().astype("datetime64[D]").astype(int)
for cl,q in c.groupby("club"):
    if cl not in lg: continue
    q=q.reset_index(drop=True); rec=np.array([(gi,cl) in ok for gi in q.game_id]); r=q[rec].reset_index(drop=True)
    if len(r)<12: continue
    z=lg[cl]; z=z[z.game_id.isin(r.game_id)]; pid,pi=np.unique(z.player_id,return_inverse=True); gi=z.game_id.map({x:i for i,x in enumerate(r.game_id)}).to_numpy()
    ST=np.zeros((len(pid),len(r)),"uint8"); MP=ST.copy(); PS=ST.copy(); ST[pi,gi]=z.st; MP[pi,gi]=np.minimum(z.mp,120); PS[pi,gi]=z.po
    PL=(MP>0)|(ST>0); cs=np.c_[np.zeros(len(pid)),ST.cumsum(1)]; rd,ra,rc=day(r.date),day(r.cut),r.ct.to_numpy(); ad=day(q.date); ac=q.ct.to_numpy(); aid={x:i for i,x in enumerate(q.game_id)}
    lastp=np.zeros((len(pid),11),"int32")
    for i in range(10,len(r)):
        j=i
        while j>0 and rd[j-1]>=ra[i]: j-=1
        if j<8: continue
        a0=max(0,j-K); cand=np.flatnonzero(PL[:,a0:j].any(1))
        if len(cand)>C: cand=cand[np.argsort(-MP[cand,a0:j].sum(1).astype(int))[:C]]
        x=np.zeros((C,K,2),"uint8"); w=slice(K-(j-a0),K); x[:len(cand),w,0]=ST[cand,a0:j]; x[:len(cand),w,1]=MP[cand,a0:j]
        t=np.zeros((K,3),"float32"); t[w,0]=np.log1p(ra[i]-rd[a0:j]); t[w,1]=rc[a0:j]; t[w,2]=1
        A=aid[r.game_id[i]]; pr=A-1
        while pr>=0 and ad[pr]>=ra[i]: pr-=1
        nx=A+1; gc=[rc[i],r.h[i],min(rd[i]-ad[pr],20) if pr>=0 else 20,ac[pr] if pr>=0 else 0,min(ad[nx]-rd[i],20) if nx<len(ad) else 20,ac[nx] if nx<len(ad) else 0,((ad<ra[i])&(ad>=ra[i]-21)).sum(),((ad>rd[i])&(ad<=rd[i]+10)).sum(),(pd.Timestamp(r.date[i]).dayofyear-182)%365/365]
        s=np.zeros((C,4),"float32"); s[:len(cand),0]=(cs[cand,j]-cs[cand,max(0,j-38)])/38; s[:len(cand),1]=(cs[cand,j]-cs[cand,max(0,j-100)])/100; f=PL[cand,:j]; s[:len(cand),2]=np.log1p(j-1-(f.shape[1]-1-f[:,::-1].argmax(1))); s[:len(cand),3]=np.log1p(j-f.argmax(1))
        ps=PS[cand,a0:j]; po=np.array([np.bincount(v[v>0],minlength=11).argmax() if (v>0).any() else 0 for v in ps])
        y=np.full(C,-1,"int8"); y[:len(cand)]=np.where(ST[cand,i]>0,1,np.where(PL[cand,i],2,0)); pp=np.zeros(C,"int32"); pp[:len(cand)]=pid[cand]; po=np.r_[po,np.zeros(C-len(cand),int)].astype("int8")
        X.append(x); T.append(t); S.append(np.c_[s,po]); G.append(gc); Y.append(y); PID.append(pp); META.append((r.game_id[i],cl,r.season[i],r.competition_id[i],rd[i]))
M=pd.DataFrame(META,columns=["game_id","club","season","comp","day"]); M.to_parquet(L.R/"squad_net_meta.parquet"); np.savez(L.R/"squad_net.npz",X=np.stack(X),T=np.stack(T),S=np.stack(S).astype("float32"),G=np.array(G,"float32"),Y=np.stack(Y),P=np.stack(PID))
print(len(M),"team matches; EPL",(M.comp=="GB1").sum(),"starters covered",(np.stack(Y)==1).sum(1).mean())
