"""RESEARCH. Checks added AFTER seeing step 1 of docs/BETFAIR_PLAN.md (2024-25): is the model's weight an artefact of a noisy last traded price, or of a leak?"""
import numpy as np, pandas as pd; from pathlib import Path
R=Path(__file__).resolve().parents[2]/"data/research"; x=pd.read_parquet(R/"betfair/baseline_2024-25.parquet"); assert set(x.season)=={"2024-25"}; rng=np.random.default_rng(1)
lg=lambda p:np.log(p/(1-p)); sg=lambda z:1/(1+np.exp(-z)); LL=lambda y,p:np.where(y==1,np.log(p),np.log1p(-p)); D=lambda *z:np.c_[np.ones(len(z[0])),np.column_stack(z)]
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
def go(name,x,q,m):
    y,g=x.y.to_numpy(),x["round"].to_numpy(); q=[lg(np.asarray(a)) for a in q]; X0,X1=D(*q),D(*q,lg(np.asarray(m))); u=np.unique(g); ix=[np.flatnonzero(g==k) for k in u]
    z=[]
    for _ in range(500): j=np.concatenate([ix[k] for k in rng.integers(0,len(u),len(u))]); z.append(fit(X1[j],y[j])[-1])
    d=LL(y,loo(X1,y,g))-LL(y,loo(X0,y,g)); s=np.bincount(np.searchsorted(u,g),d); s=s[rng.integers(0,len(u),(4000,len(u)))].sum(1)
    print(f"{name:52s} n {len(x):5d} | model weight {fit(X1,y)[-1]:+.2f} ({np.percentile(z,2.5):+.2f}, {np.percentile(z,97.5):+.2f}) | blend gain {d.sum():+5.1f} ({np.percentile(s,2.5):+.1f}, {np.percentile(s,97.5):+.1f}) | market alone {LL(y,loo(X0,y,g)).sum():.1f}")
t=pd.read_parquet(R/"betfair/ticks.parquet"); t=t[t.market.isin(x.market)]; t["ip"]=1/t.price
for a,b,n in ((-60,-30,"avg30"),(-30,0,"avg0")):
    w=t[t["min"].between(a,b)].groupby(["market","sel"]).ip.agg(["median","size"]).reset_index().rename(columns={"median":n,"size":n+"_n"}); x=x.merge(w,on=["market","sel"],how="left")
for m in "AB": go(f"last trade at 30 min, model {m} (step 1)",x,[1/x.p30],x[m])
z=x[x.avg30_n>=5].reset_index(drop=True); go("  same, rows with 5+ trades from 60 to 30 min",z,[1/z.p30],z.A); go("  median of those trades instead of the last",z,[z.avg30],z.A); go("  both prices",z,[1/z.p30,z.avg30],z.A)
z=x[x.p5.notna()].reset_index(drop=True); go("  last trade at 5 min",z,[1/z.p5],z.A)
z=x[x.avg0_n>=5].reset_index(drop=True); go("  median of trades from 30 min to kick-off",z,[z.avg0],z.A); go("  last trades at 30 and 5 min and that median",z,[1/z.p30,1/z.p5,z.avg0],z.A)
s=x.copy(); s["A"]=s.groupby(["fixture","position"]).A.transform(lambda v:v.sample(frac=1,random_state=3).to_numpy()); go("placebo: model shuffled inside match and position",s,[1/s.p30],s.A)
h=x[x["round"]<=19].reset_index(drop=True); go("gameweeks 1-19",h,[1/h.p30],h.A); h=x[x["round"]>19].reset_index(drop=True); go("gameweeks 20-38",h,[1/h.p30],h.A)
w=pd.concat([pd.read_parquet(q) for q in R.glob("goals_v2_2024-25_*.parquet")]); w=w[(w.started==1)&(w.position!="GKP")]; print("leak check: correlation of expected minutes given a start with the actual minutes",round(w.e_minutes_start.corr(w.minutes),3))
