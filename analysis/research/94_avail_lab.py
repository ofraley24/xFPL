"""Availability variants, walk-forward by season: 94_avail_lab.py <test season> <horizon 24|last> <variant,...> (research venv: LightGBM)"""
import lightgbm as lgb
import sys,json,time; from pathlib import Path; import numpy as np, pandas as pd
R=Path(__file__).resolve().parents[2]/"data/research"; KEY=["season","fixture","element"]
def balance(ps,pb,pn,g,nsub,it=60):   # as 43_full
    G=g.max()+1; c=np.zeros(G); b=np.zeros(G)
    for _ in range(it):
        es,eb=ps*np.exp(c[g]),pb*np.exp(b[g]); z=pn+es+eb; s,u=es/z,eb/z
        S,U=np.bincount(g,s,G),np.bincount(g,u,G); c+=np.clip((11-S)/np.maximum(np.bincount(g,s*(1-s),G),.3),-1,1)*.8; b+=np.clip((nsub-U)/np.maximum(np.bincount(g,u*(1-u),G),.3),-1,1)*.8
    return s,u,1-s-u
NS={"2021-22":2.65,"2022-23":None}
def load(hz):
    d=pd.read_parquet(R/"av_design.parquet"); f=pd.read_parquet(R/f"ff_{hz}.parquet"); d=d.merge(f,on=KEY,validate="1:1")
    g=[d.season,d.fixture,d.was_home]; k=d.c_k.fillna(1.); pos=d.fp.fillna(d.position); v=(d.t_st5.fillna(0)*(1-k)).where(d.c_k.notna())
    d["v_pos"]=v.groupby(g+[pos]).transform("sum",min_count=1)-v; d["v_team"]=v.groupby(g).transform("sum",min_count=1)-v
    d["r_h8"]=d.h_fit8.groupby(g+[d.position]).rank(ascending=False); d["r_avail"]=(d.h_fit8.where(k>0)).groupby(g+[d.position]).rank(ascending=False); d["r_sum"]=(d.h_fit8.fillna(0)*k).groupby(g+[d.position]).transform("sum")
    pv=d[["season","code","round","c_k"]].drop_duplicates(["season","code","round"]); pv["p_k1"]=pv.groupby(["season","code"]).c_k.shift(1); pv["p_k2"]=pv.groupby(["season","code"]).c_k.shift(2)
    return d.merge(pv.drop(columns="c_k"),on=["season","code","round"],how="left")
def cols(d,v):
    B=[c for c in d if c[:2] in ("b_","t_")]; F=["c_k","c_cop","c_back","c_age","c_status","v_pos","v_team","p_k1","p_k2"]
    H=["c_type"]+[c for c in d if c.startswith("h_") ]+["r_h8","r_avail","r_sum"]; X=[c for c in d if c.startswith("x_") and c not in("x_ep","x_form","x_pen")]
    return {"v3":B+F,"hist":B+F+H,"crowd":B+F+X,"both":B+F+H+X}[v]
def fit(Xa,ya,Xb,seeds=(1,2,3),w=None):
    P=0
    for s,(lv,ms,lr,n,ff) in zip(seeds,((16,200,.05,220,.6),(10,300,.035,380,.5),(8,400,.05,280,.4))):
        m=lgb.LGBMClassifier(objective="multiclass",n_estimators=n,learning_rate=lr,num_leaves=lv,min_child_samples=ms,reg_lambda=5,colsample_bytree=ff,subsample=.8,subsample_freq=1,max_bin=127,random_state=s,n_jobs=4,verbose=-1).fit(np.asarray(Xa,"float32"),np.asarray(ya,"float32"),sample_weight=w); P=P+m.predict_proba(np.asarray(Xb,"float32"))
    return P/len(seeds)
def finish(q,P,ns):
    m=(q.c_k.fillna(1).to_numpy()>0).astype(float); s,u=P[:,1]*m,P[:,2]*m; g=pd.factorize(q.fixture.astype(str)+q.was_home.astype(str))[0]; s,u,n=balance(s,u,1-s-u,g,ns); return np.c_[n,s,u]
def nsub(d,ts):
    fs="b_five_subs" if "b_five_subs" in d else None; q=d[d.season<ts]; 
    if fs: e=d.loc[d.season==ts,fs].mode()[0]; z=q[q[fs]==e]; q=z if len(z) else q
    return ((q.started==0)&(q.minutes>0)).groupby([q.season,q.fixture,q.was_home]).sum().mean()
def score(q,P):
    l=-np.log(np.clip(P[np.arange(len(q)),q.y.to_numpy()],1e-6,1)); h=q.c_k.notna().to_numpy(); o=h&(q.own>=.01).to_numpy(); return [round(l[h].mean(),4),round(l[o].mean(),4)]
if __name__=="__main__":
    ts,hz,VS=sys.argv[1],sys.argv[2],sys.argv[3].split(","); d=load(hz); tr,q=d[d.season<ts],d[d.season==ts].reset_index(drop=True); ns=nsub(d,ts); o=q[KEY].copy()
    for v in VS:
        t=time.time(); C=cols(d,v); P=finish(q,fit(tr[C],tr.y,q[C]),ns); print(ts,hz,v,len(C),score(q,P),round(time.time()-t),"s",flush=True)
        for j,z in enumerate("nsu"): o[f"{v}_{z}"]=P[:,j]
    o.to_parquet(R/f"lab_{ts}_{hz}.parquet",index=False)
