"""Every registered player: full expectation with the live vs new availability (live xP given start / sub), team-balanced."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd
def balance(ps,pb,pn,g,nsub,it=60):
    """One log-odds shift per team-match for start:none and sub:none so that starts sum to 11 and substitute appearances to nsub."""
    G=g.max()+1; c=np.zeros(G); b=np.zeros(G)
    for _ in range(it):
        es,eb=ps*np.exp(c[g]),pb*np.exp(b[g]); z=pn+es+eb; s,u=es/z,eb/z
        S,U=np.bincount(g,s,G),np.bincount(g,u,G); c+=np.clip((11-S)/np.maximum(np.bincount(g,s*(1-s),G),.3),-1,1)*.8; b+=np.clip((nsub-U)/np.maximum(np.bincount(g,u*(1-u),G),.3),-1,1)*.8
    return s,u,1-s-u
def nsub(ts):
    d=L.master("2025-26" if ts=="2025-26" else "2024-25"); e=d[d.season==ts].five_subs.mode()[0]; q=d[(d.season<ts)&(d.five_subs==e)]
    q=q if len(q) else d[d.season<ts]; return ((q.started==0)&(q.minutes>0)).groupby([q.season,q.fixture,q.was_home]).sum().mean()
def table(seasons):
    a=pd.read_parquet(L.S/"avail.parquet"); a=a[a.season.isin(seasons)]
    a=a.merge(pd.concat([pd.read_parquet(L.R/f"avail2_{t}.parquet") for t in seasons]),on=L.KEY,validate="1:1")
    f=pd.read_parquet(L.S/"full_xp.parquet",columns=L.KEY+["xp_start","xp_sub"]); a=a.merge(f,on=L.KEY,how="left").fillna({"xp_start":0,"xp_sub":0}).reset_index(drop=True)
    out=[]
    for t,x in a.groupby("season"):
        x=x.copy(); g=pd.factorize(x.fixture.astype(str)+x.was_home.astype(str))[0]; n=nsub(t)
        for k,c in (("live",["p_start","p_sub","p_none"]),("new",["start","sub","none"])):
            s,u,z=balance(*[x[i].to_numpy(float) for i in c],g,n); x[f"{k}_s"],x[f"{k}_u"],x[f"{k}_n"]=s,u,z
            x[f"xp_{k}"]=x.p_start*x.xp_start+x.p_sub*x.xp_sub if k=="live" else x.start*x.xp_start+x["sub"]*x.xp_sub; x[f"xpb_{k}"]=s*x.xp_start+u*x.xp_sub
        out.append(x)
    return pd.concat(out,ignore_index=True)
if __name__=="__main__":
    x=table(L.DEV); own=pd.read_parquet(L.R/"extra.parquet",columns=L.KEY+["own"]); x=x.merge(own,on=L.KEY,how="left"); y=x.cls.to_numpy()
    for k,c in (("live",["p_none","p_start","p_sub"]),("live balanced",["live_n","live_s","live_u"]),("new",["none","start","sub"]),("new balanced",["new_n","new_s","new_u"])):
        l=pd.Series(-np.log(np.clip(x[c].to_numpy()[np.arange(len(x)),y],1e-6,1))); print(f"{k:14s} log loss {l.mean():.4f}",l.groupby(x.season).mean().round(4).to_dict())
    for nm,z in (("all",x),("own>=1%",x[x.own>=.01])):
        for c in ("xp_live","xpb_live","xp_new","xpb_new"): print(nm,c,{a:round(v,4) for a,v in L.metrics(z,c).items()},np.round(L.boot(z,c,"xpb_live",n=400),4))
    for k in ("s","u"):
        for m in ("live","new"):
            q=pd.qcut(x[f"{m}_{k}"].rank(method="first"),10,labels=False); print(m,k,(x.groupby(q).apply(lambda g:(g.cls==(1 if k=="s" else 2)).mean()-g[f"{m}_{k}"].mean())).round(3).tolist())
