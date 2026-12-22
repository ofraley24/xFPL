"""Bonus ranking screen: Plackett-Luce log-likelihood of the BPS order on actual events; candidates for the player's baseline."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd
from joblib import Parallel, delayed
X13=L.mod("x13","analysis/13_xp_model.py")
def ll(b,X,fx,bps):
    o=np.lexsort((-bps,fx)); X,fc=X[o],fx[o]; s=X@b; t=0.
    st=np.flatnonzero(np.r_[True,fc[1:]!=fc[:-1]]); en=np.r_[st[1:],len(fc)]
    for i,j in zip(st,en):
        for k in range(3): z=s[i+k:j]; t+=z[0]-(z.max()+np.log(np.exp(z-z.max()).sum()))
    return t
def one(ts):
    d=pd.read_parquet(L.R/f"fold_{ts}.parquet").merge(pd.read_parquet(L.R/"extra.parquet"),on=L.KEY,how="left"); d=d[d.started==1].reset_index(drop=True); tr=(d.season<ts).to_numpy()
    f=lambda c:d[c].to_numpy(float); lg=lambda n,k:np.log((d[f"F365_{n}"]+k*((d[f"F365_{n}"][tr].groupby(d.position[tr]).sum()/(d.F365_min[tr].groupby(d.position[tr]).sum()/90)).reindex(d.position).to_numpy()))/(d.F365_min/90+k)).to_numpy()
    B,fx=X13.bonus_rows(d,d[["log_bps90"]])
    # role-free baseline BPS: BPS minus goals, assists, clean sheets, regressed out within season (so rule changes cancel)
    ex={"live":[], "infl":[lg("influence",5)],"creat":[np.log(np.clip(d.F365_creativity+5*10,1,None)/(d.F365_min/90+5)).to_numpy()],"threat":[np.log((d.F365_threat+50)/(d.F365_min/90+5)).to_numpy()],
        "lam":[np.log(f("lam_f")),np.log(f("lam_a"))]}
    ex["infl+creat+threat"]=ex["infl"]+ex["creat"]+ex["threat"]; ex["all"]=ex["infl+creat+threat"]+ex["lam"]
    m90=(f("minutes")>=90).astype(float); ex["mins"]=[f("minutes")/90,m90]; ex["all+mins"]=ex["all"]+ex["mins"]
    red=[f("red_cards"),f("penalties_missed"),f("own_goals")]; ex["red/pm/og"]=red; ex["all+mins+red"]=ex["all+mins"]+red
    pm,pfw=f("pos_MID"),f("pos_FWD"); bp=f("log_bps90"); ex["pos x bps"]=[bp*f("pos_DEF"),bp*pm,bp*pfw]; ex["assist x pos"]=[f("assists")*pm,f("assists")*pfw]
    out=[]
    ag=int(ts[:4])-1-d.season.str[:4].astype(int).to_numpy()
    for k,v in ex.items():
        X=np.column_stack([B]+v) if v else B; X=X.copy(); X[:,-len(v) or len(X[0]):]-=X[tr][:,-len(v) or len(X[0]):].mean(0)
        b,_=X13.fit_pl(X[tr],fx[tr],f("bps")[tr]+np.random.default_rng(0).random(tr.sum())*1e-3); out.append((k,ts,ll(b,X[~tr],fx[~tr],f("bps")[~tr])))
    r=ag<3; b,_=X13.fit_pl(B[tr&r],fx[tr&r],f("bps")[tr&r]); out.append(("last 3 seasons",ts,ll(b,B[~tr],fx[~tr],f("bps")[~tr])))
    return out
r=pd.DataFrame(sum(Parallel(6)(delayed(one)(t) for t in L.DEV),[]),columns=["c","f","ll"]).pivot(index="c",columns="f",values="ll"); r=(r-r.loc["live"]).round(1); r["tot"]=r.sum(axis=1); print(r.sort_values("tot",ascending=False).to_string())
