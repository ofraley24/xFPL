"""RESEARCH. Shared scoring for the Betfair study (docs/BETFAIR_PLAN.md): goals models against each other and against the 30-minute price."""
import numpy as np, pandas as pd; from pathlib import Path
R=Path(__file__).resolve().parents[2]/"data/research"; B=R/"betfair"; K=["season","fixture","element"]; SE=["2020-21","2021-22","2022-23","2023-24","2024-25"]
lg=lambda p:np.log(p/(1-p)); sg=lambda z:1/(1+np.exp(-z)); LL=lambda y,p:np.where(y==1,np.log(p),np.log1p(-p)); P=lambda g:-np.expm1(-np.asarray(g,float)); D=lambda *z:np.c_[np.ones(len(z[0])),np.column_stack(z)]
def fit(X,y):
    b=np.zeros(X.shape[1])
    for _ in range(30):
        p=sg(X@b); s=np.linalg.solve((X*(p*(1-p))[:,None]).T@X,X.T@(y-p)); b+=s
        if abs(s).max()<1e-9: break
    return b
def loo(X,y,g):
    p=np.empty(len(y))
    for k in np.unique(g): t=g==k; p[t]=sg(X[t]@fit(X[~t],y[~t]))
    return p
def ci(d,g,n=4000,seed=0):
    "Sum of d with a 95% interval, resampling the blocks g."
    u,i=np.unique(np.asarray(g),return_inverse=True); s=np.bincount(i,np.asarray(d)); q=s[np.random.default_rng(seed).integers(0,len(u),(n,len(u)))].sum(1); return d.sum(),*np.percentile(q,[2.5,97.5])
F=lambda t:f"{t[0]:+6.1f} ({t[1]:+.1f}, {t[2]:+.1f})"
def rates(seasons=SE):
    x=pd.concat([pd.read_parquet(B/f"rates_{s}.parquet") for s in seasons],ignore_index=True); x=x[x.position!="GKP"].reset_index(drop=True); x["y"]=(x.goals_scored>0).astype(int); x["gw"]=x.season+"_"+x["round"].astype(str); return x
def price(x):
    s=pd.read_parquet(B/"scorer_prices.parquet",columns=K+["p30","age30"],filters=[("season","==","2024-25")]); return x.merge(s,on=K,how="left",validate="1:1")
def compare(x,new,old,name):
    d=LL(x.y,P(x[new]))-LL(x.y,P(x[old])); print(f"{name:46s} n {len(x):6d}  {F(ci(d,x.gw))}"+("   by season "+" ".join(f"{s[2:]} {v:+.1f}" for s,v in pd.Series(d).groupby(x.season.to_numpy()).sum().items()) if x.season.nunique()>1 else "")); return d
def blend(x,g,name):
    z=x[x.p30.notna()]; y,k=z.y.to_numpy(),z["round"].to_numpy(); q,m=lg(1/z.p30.to_numpy()),lg(P(z[g])); a=loo(D(q),y,k); b=loo(D(q,m),y,k); f=fit(D(q,m),y)
    print(f"{name:20s} n {len(z)}  model alone minus market alone {F(ci(LL(y,P(z[g]))-LL(y,a),k))}   blend minus market alone {F(ci(LL(y,b)-LL(y,a),k))}   weights price {f[1]:.2f} model {f[2]:.2f}")
