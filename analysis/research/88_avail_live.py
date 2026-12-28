"""As 75_avail_flags (learned flags only) on the features v3 can have live: 88_avail_live.py <season>. live = 51_squad_v3 train;
ci = the same model on 2025-26 rows rebuilt from the live sources. Original header: Availability with injury flags (24 h before the deadline), with / without outside squad data: 75_avail_flags.py <season>
heuristic: P x chance of playing, then team balance (live). learned: flags are model inputs (missing before 2020-21), then ruled-out players zeroed and balanced."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import re, lib_player as L, numpy as np, pandas as pd
src=(Path(__file__).parent/"33_avail_tune.py").read_text(encoding="utf8").split("p1=G(X1")[0]
exec(compile(src.replace("Path(__file__).parent","Path(r'%s')"%Path(__file__).parent),"a33","exec"))
F43=L.mod("f43","analysis/research/43_full.py")
h=pd.read_parquet(L.ROOT/"data/interim/hist_flags_transfers.parquet"); h=h[h.best&(h.target_h==24)&(h.season<=ts)].drop_duplicates(["season","round","element"])   # nothing after the test season is read
RET=re.compile(r"(?:Expected back|Suspended until)\s+(\d{1,2})\s+([A-Z][a-z]{2})")   # as 26_forecast
q=d[["season","round","element","kickoff_time"]].merge(h[["season","round","element","status","chance_of_playing_next_round","news","news_added","snapshot_utc"]],on=["season","round","element"],how="left")
has=q.status.notna().to_numpy(); k=np.where(has,1.,np.nan); back=np.full(len(q),np.nan)
for i in np.flatnonzero(has&(q.news.fillna("")!="").to_numpy()):
    m_=RET.search(q.news[i]); 
    if m_:
        b=pd.Timestamp(f"{m_[1]} {m_[2]} {q.snapshot_utc[i].year}"); b=b+pd.DateOffset(years=1) if b<q.snapshot_utc[i]-pd.Timedelta(days=60) else b
        back[i]=(b-q.kickoff_time[i]).total_seconds()/86400
        if back[i]>0: k[i]=0; continue
c_=q.chance_of_playing_next_round.to_numpy(float)/100; st_=q.status.isin(["i","s","n","u"]).to_numpy()&np.isnan(back); k=np.where(has&(k>0),np.where(st_,0,np.fmin(k,np.nan_to_num(c_,nan=1.))),k)
age=(q.snapshot_utc-pd.to_datetime(q.news_added,utc=True,errors="coerce").dt.tz_localize(None)).dt.total_seconds()/86400
Fl=pd.DataFrame({"f_k":k,"f_cop":np.where(has,np.nan_to_num(c_,nan=1.),np.nan),"f_back":back,"f_age":np.where(has&(q.news.fillna("")!="").to_numpy(),age,np.nan),"f_status":np.where(has,q.status.map({"a":0,"d":1,"i":2,"s":3,"n":4,"u":5}),np.nan)})
# flag at the previous gameweek and vacated / returning starts among team-mates in the same position
pv=d[["season","code","round"]].assign(k=k).drop_duplicates(["season","code","round"]); pv["f_k1"]=pv.groupby(["season","code"]).k.shift(1); pv["f_k2"]=pv.groupby(["season","code"]).k.shift(2)
Fl=Fl.join(d[["season","code","round"]].merge(pv.drop(columns="k"),on=["season","code","round"],how="left")[["f_k1","f_k2"]])
V3=L.ROOT/"data/models_v3"; OLD=[f for f in sorted(V3.glob("squad_train_*.parquet")) if f.stem[-7:]<ts]
FT=lambda n:OLD+[V3/(f"squad_train_{ts}.parquet" if n=="live" else f"squad_rebuild_{ts}.parquet")]
def add(name):
    if name=="none": pos=d.position; s5=d.es3; T=None
    else:
        T=d[L.KEY].merge(pd.concat([pd.read_parquet(f).assign(player_id=0) for f in FT(name)]),on=L.KEY,how="left",validate="1:1"); pos=T.fp.fillna(d.position); s5=T.t_st5.fillna(0)
    g=[d.season,d.fixture,d.was_home,pos]; v=pd.Series(s5.to_numpy(float)*(1-np.where(has,k,1.))); v=v.where(has); e=pd.DataFrame({"f_vac":v.groupby(g).transform("sum",min_count=1)-v,"f_vac_team":v.groupby(g[:3]).transform("sum",min_count=1)-v})
    return T,e
gte=pd.factorize(d.fixture[te].astype(str)+d.was_home[te].astype(str))[0]; ns=F43.nsub(ts); kk=np.where(has[te],k[te],1.); hs=has[te]; own=(d.own>=.01).to_numpy()[te]; yy=y[te]
def go(X): return (G(X,2,350,.035,10,300,10)+G(X,3,250,.05,8,400,20)+G(X,1,220,.05,16,200,5))/3
def bal(P,mult): 
    s,b=P[:,1]*mult,P[:,2]*mult; s,b,n=F43.balance(s,b,1-s-b,gte,ns); return np.c_[n,s,b]
def rep(P): l=-np.log(np.clip(P[np.arange(len(yy)),yy],1e-6,1)); return round(l[hs].mean(),4),round(l[hs&own].mean(),4)
o=d.loc[te,L.KEY+["round","own"]].reset_index(drop=True); o["has"]=hs; o["k"]=kk; r={}
for name in ["live"]+(["ci"] if ts=="2025-26" else []):
    T,e=add(name); X=pd.concat([X2,T[[c for c in T if c.startswith("t_")]].astype(float),Fl,e],axis=1); P=bal(go(X),(kk>0).astype(float)); r[name]=rep(P)
    for j,z in enumerate(("n","s","u")): o[f"{name}_learn_{z}"]=P[:,j]
q=pd.read_parquet(L.R/f"tmf_{ts}.parquet"); assert (q[L.KEY].to_numpy()==o[L.KEY].to_numpy()).all()
for v in ("v2_heur","v2_learn","nb_learn"): r[v]=rep(q[[v+"_n",v+"_s",v+"_u"]].to_numpy())
o.to_parquet(L.R/f"tmL_{ts}.parquet"); print(ts,"rows",hs.sum(),r,flush=True)
