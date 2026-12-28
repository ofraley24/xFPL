"""Deadline-as-of features from the four-a-day FPL archive (91), for two forecast times: 24 h before the deadline and the last snapshot >= 90 min before it.
c_ current flag, x_ crowd (transfers, ownership, price), h_ history: were past absences injuries or not (earlier fixtures only, their own deadline flags).
92_flag_features.py -> data/research/ff_24.parquet, ff_last.parquet"""
import sys,re; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd
from joblib import Parallel, delayed
R=L.R; SE=["2021-22","2022-23","2023-24","2024-25","2025-26"]
RET=re.compile(r"(?:Expected back|Suspended until)\s+(\d{1,2})\s+([A-Z][a-z]{2})")
TYPE=[("knock",1),("illness|ill |virus|covid",2),("hamstring|groin|calf|thigh|muscle",3),("knee|ankle|foot|achilles|leg|hip|back|shoulder|wrist|hand|fracture",4),("suspend",5),("personal|compassion",6),("fitness",7),("loan|transfer|joined|left|departed|contract|permanent",8),("international|cup of nations|afcon|asian cup",9)]
def ntype(s):
    s=str(s).lower()
    if s in ("","nan","none"): return 0
    for p,i in TYPE:
        if re.search(p,s): return i
    return 10
def flags(q):
    """availability factor k as 26_forecast computes it, plus its parts; needs kickoff_time."""
    news=q.news.astype(object).fillna(""); back=np.full(len(q),np.nan); yr=q.snap.dt.year.to_numpy(); pat=news.map(lambda s:RET.search(s) if s else None)
    for i,m in enumerate(pat):
        if m:
            b=pd.Timestamp(f"{m[1]} {m[2]} {yr[i]}") if not (m[1]=="29" and m[2]=="Feb") else pd.Timestamp(yr[i],3,1); b=b+pd.DateOffset(years=1) if b<q.snap.iloc[i]-pd.Timedelta(days=60) else b
            back[i]=(b-q.kickoff_time.iloc[i]).total_seconds()/86400
    c=q.chance_of_playing_next_round.to_numpy(float)/100; st=q.status.astype(object); hard=st.isin(["i","s","n","u"]).to_numpy()&np.isnan(back)
    k=np.where(back>0,0,np.where(hard,0,np.fmin(1.,np.nan_to_num(c,nan=1.))))
    na=pd.to_datetime(q.news_added.astype(object),utc=True,errors="coerce").dt.tz_localize(None); age=(q.snap-na).dt.total_seconds()/86400
    return pd.DataFrame({"c_k":k,"c_cop":np.nan_to_num(c,nan=1.),"c_back":back,"c_age":np.where(news!="",age,np.nan),"c_status":st.map({"a":0,"d":1,"i":2,"s":3,"n":4,"u":5}).to_numpy(float),"c_type":news.map(ntype).to_numpy(float)},index=q.index)
def season(s,base):
    a=pd.read_parquet(R/f"fplcache_{s}.parquet"); a["hb"]=(a.deadline-a.snap).dt.total_seconds()/3600; a=a[a.hb>=1.5]; sn=a[["round","snap","hb"]].drop_duplicates(); O={}
    b=base[base.season==s]
    for tag,T in (("24",24.),("last",0.)):
        w=sn.assign(d=(sn.hb-T).abs()).sort_values("d").drop_duplicates("round"); 
        p=sn.merge(w[["round","hb"]].rename(columns={"hb":"h0"}),on="round"); p=p.assign(d=(p.hb-p.h0-24).abs()).sort_values("d").drop_duplicates("round")   # a day earlier, for the last day's transfers
        x=a.merge(w[["round","snap"]],on=["round","snap"]); y=a.merge(p[p.d<9][["round","snap"]],on=["round","snap"])[["round","element","transfers_in_event","transfers_out_event","selected_by_percent","chance_of_playing_next_round"]].rename(columns={"transfers_in_event":"in1","transfers_out_event":"out1","selected_by_percent":"sel1","chance_of_playing_next_round":"cop1"})
        x=b.merge(x.drop(columns=["season","code"]).drop_duplicates(["round","element"]),on=["round","element"],how="left").merge(y.drop_duplicates(["round","element"]),on=["round","element"],how="left"); hv=x.snap.notna()
        F=pd.DataFrame(index=x.index); q=x[hv]; F=F.join(flags(q)); o=q.selected_by_percent/100*q.total_players; i,u=q.transfers_in_event,q.transfers_out_event
        F.loc[hv,"c_hb"]=q.hb if "hb" in q else np.nan
        F.loc[hv,"x_sell"]=np.log1p(u)-np.log(o+2000); F.loc[hv,"x_buy"]=np.log1p(i)-np.log(o+2000); F.loc[hv,"x_net"]=(i-u)/(o+20000)
        F.loc[hv,"x_sell1"]=np.log1p((u-q.out1).clip(lower=0))-np.log(o+2000); F.loc[hv,"x_net1"]=((i-q.in1)-(u-q.out1))/(o+20000); F.loc[hv,"x_own"]=np.log10(q.selected_by_percent+.05); F.loc[hv,"x_price"]=q.cost_change_event; F.loc[hv,"x_ep"]=q.ep_next; F.loc[hv,"x_form"]=q.form; F.loc[hv,"x_pen"]=q.penalties_order
        g=[x.fixture,x.was_home]
        for c in ("x_sell","x_net","x_sell1","x_own"): F[c+"_rk"]=F[c].groupby(g).rank(pct=True)
        gp=g+[x.position]; F["x_ownshare"]=(10**F.x_own)/(10**F.x_own).groupby(gp).transform("sum")
        O[tag]=pd.concat([x[L.KEY],F],axis=1)
    return O
def history(d,k):
    """h_ features: loops over each player's fixtures in time order; row i sees only fixtures of earlier gameweeks."""
    c=d.code.to_numpy(); st=d.started.to_numpy(float); pl=(d.minutes>0).to_numpy(float); k=np.asarray(k,float); gw=(d.season+d["round"].astype(str)).to_numpy(); se=d.season.to_numpy()
    N=["h_fit3","h_fit8","h_fit20","h_nfit","h_unfit5","h_unfit15","h_missfl","h_runx","h_since","h_stret","h_fitpl8"]; H=np.full((len(d),len(N)),np.nan); i=0; n=len(d)
    while i<n:
        j=i
        while j<n and c[j]==c[i]: j+=1
        xs={3:[0.,0.],8:[0.,0.],20:[0.,0.]}; pp=[0.,0.]; past=[]; a=i
        while a<j:
            b=a
            while b<j and gw[b]==gw[a]: b+=1
            u=[p[0]<1 for p in past if p[0]==p[0]]; r=np.full(len(N),np.nan)
            if u:
                for z,h in enumerate((3,8,20)): r[z]=xs[h][0]/(xs[h][1]+.3)
                r[3]=xs[20][1]; r[4]=sum(u[-5:]); r[5]=sum(u[-15:]); miss=[p for p in past if p[0]==p[0] and p[1]==0]; r[6]=float(miss[-1][0]<1) if miss else -1
                t=0
                for p in reversed(past):   # current run of fixtures not started although unflagged
                    if p[1]==0 and p[0]==1: t+=1
                    elif p[1]==0 and p[0]<1: continue
                    else: break
                r[7]=t; s0=0
                for v in reversed(u):
                    if v: break
                    s0+=1
                r[8]=min(s0,40); w=[p[1] for p in past if p[0]==p[0]][len(u)-s0:]; r[9]=(sum(w)/(len(w)+.5)) if any(u) else np.nan; r[10]=pp[0]/(pp[1]+.3)
            H[a:b]=r
            for t in range(a,b):
                past.append((k[t],st[t])); past=past[-45:]
                if k[t]==1:
                    for h in xs: xs[h][0]=xs[h][0]*.5**(1/h)+st[t]; xs[h][1]=xs[h][1]*.5**(1/h)+1
                    pp[0]=pp[0]*.5**(1/8)+pl[t]; pp[1]=pp[1]*.5**(1/8)+1
            a=b
        i=j
    return pd.DataFrame(H,columns=N,index=d.index)
if __name__=="__main__":
    d=L.master("2025-26").sort_values(["code","kickoff_time","fixture"]).reset_index(drop=True)
    base=d[["season","round","fixture","element","was_home","position","kickoff_time"]]; o=Parallel(5)(delayed(season)(s,base) for s in SE)
    # 2020-21 flags from the older, sparser archive (training only)
    h=pd.read_parquet(L.ROOT/"data/interim/hist_flags_transfers.parquet"); h=h[h.best&(h.target_h==24)&(h.season=="2020-21")].drop_duplicates(["season","round","element"]).rename(columns={"snapshot_utc":"snap"})
    q=base[base.season=="2020-21"].merge(h.drop(columns=["deadline"]),on=["season","round","element"]); old=pd.concat([q[L.KEY],flags(q)],axis=1)
    T={t:pd.concat([old]+[x[t] for x in o],ignore_index=True) for t in ("24","last")}
    H=pd.concat([d[L.KEY],history(d,d[L.KEY].merge(T["last"][L.KEY+["c_k"]],on=L.KEY,how="left").c_k)],axis=1)
    for t in T: x=d[L.KEY].merge(T[t],on=L.KEY,how="left",validate="1:1").merge(H,on=L.KEY,validate="1:1"); x.to_parquet(R/f"ff_{t}.parquet",index=False); print(t,x.shape,x.groupby("season").c_k.agg([lambda v:v.notna().mean(),"mean"]).round(3).T.to_string())
    z=d[L.KEY+["started","minutes"]].merge(pd.read_parquet(R/"ff_24.parquet")[L.KEY+["c_k"]],on=L.KEY).merge(pd.read_parquet(R/"ff_last.parquet")[L.KEY+["c_k"]].rename(columns={"c_k":"kl"}),on=L.KEY); z=z[z.kl.notna()&(z.season>="2021-22")&(z.season<="2024-25")]
    print("flag changed in the last day:",(z.c_k!=z.kl).sum()); print(z[z.c_k!=z.kl].groupby(["c_k","kl"]).agg(n=("started","size"),started=("started","mean")).query("n>15").round(3).to_string())
