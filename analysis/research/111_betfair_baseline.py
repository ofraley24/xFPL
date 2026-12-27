"""RESEARCH. Step 1 of docs/BETFAIR_PLAN.md: the goals model against Betfair's scorer price 30 minutes out, 2024-25 only. Prints; writes baseline_2024-25.parquet."""
import glob,hashlib,sys; from pathlib import Path; import numpy as np, pandas as pd
ROOT=Path(__file__).resolve().parents[2]; R=ROOT/"data/research"; B=R/"betfair"; SE="2024-25"; K=["season","fixture","element"]; rng=np.random.default_rng(0)
print("plan sha256",hashlib.sha256((ROOT/"docs/BETFAIR_PLAN.md").read_bytes()).hexdigest()[:16])
lg=lambda p:np.log(p/(1-p)); sg=lambda z:1/(1+np.exp(-z)); LL=lambda y,p:np.where(y==1,np.log(p),np.log1p(-p))
def fit(X,y):
    b=np.zeros(X.shape[1])
    for _ in range(30):
        p=sg(X@b); s=np.linalg.solve((X*(p*(1-p))[:,None]).T@X,X.T@(y-p)); b+=s
        if abs(s).max()<1e-9: break
    return b
D=lambda *z:np.c_[np.ones(len(z[0])),np.column_stack(z)]
def loo(X,y,g):
    p=np.empty(len(y))
    for k in np.unique(g): t=g==k; p[t]=sg(X[t]@fit(X[~t],y[~t]))
    return p
def ci(d,g,n=4000):
    u,i=np.unique(g,return_inverse=True); s=np.bincount(i,d); q=s[rng.integers(0,len(u),(n,len(u)))].sum(1); return f"{d.sum():+7.1f} ({np.percentile(q,2.5):+.1f}, {np.percentile(q,97.5):+.1f})"
def bootfit(X,y,g,n=1000):
    u=np.unique(g); ix=[np.flatnonzero(g==k) for k in u]; return np.array([(lambda j:fit(X[j],y[j]))(np.concatenate([ix[k] for k in rng.integers(0,len(u),len(u))])) for _ in range(n)])
d=pd.read_parquet(B/"scorer_prices.parquet",filters=[("season","==",SE)]).drop(columns=["round","position","result"])
for a,n in (("A","v2"),("B","v2_odds")):
    w=pd.concat(map(pd.read_parquet,glob.glob(str(R/f"goals_{n}_{SE}_*.parquet")))); w[a]=-np.expm1(-w.e_goals_start)
    base=w[(w.started==1)&(w.position!="GKP")][K+["round","position"]] if a=="A" else base; base=base.merge(w[K+[a]],on=K,validate="1:1")
g=pd.read_parquet(ROOT/"data/analysis/master.parquet",columns=K+["goals_scored"],filters=[("season","==",SE)]); f=base.merge(g,on=K,validate="1:1").merge(d,on=K,how="left",validate="1:1"); f["y"]=(f.goals_scored>0).astype(int)
x=f[f.p30.notna()].reset_index(drop=True); u=f[f.p30.isna()]; y=x.y.to_numpy(); G=x["round"].to_numpy(); q=(1/x.p30).to_numpy(); x["mkt"]=q
assert set(f.season)=={SE} and ((q>0)&(q<1)).all()
print(f"starters {len(f)}, priced {len(x)}: scored {y.sum()}, expected by price {q.sum():.0f}, A {x.A.sum():.0f}, B {x.B.sum():.0f}\nno price: {len(u)}, scored {u.y.sum()}, A {u.A.sum():.0f}, B {u.B.sum():.0f}")
m1=loo(D(lg(q)),y,G); P={"price":q,"market alone":m1}; P.update({k:x[k].to_numpy() for k in "AB"}); P.update({f"{k} recalibrated":loo(D(lg(x[k])),y,G) for k in "AB"}); P.update({f"blend with {k}":loo(D(lg(q),lg(x[k])),y,G) for k in "AB"})
x["alone"]=m1; x["blendB"]=P["blend with B"]
print("\nlog-likelihood, difference from the market alone (above zero = better)"); print(f"  constant rate {ci(LL(y,np.full(len(y),y.mean()))-LL(y,m1),G)}")
for k,p in P.items(): print(f"  {k:16s} total {LL(y,p).sum():8.1f}  vs market alone {ci(LL(y,p)-LL(y,m1),G)}")
print("  B minus A        ",ci(LL(y,P["B"])-LL(y,P["A"]),G)," B minus price",ci(LL(y,P["B"])-LL(y,q),G))
print("\nfits on the whole season"); b=fit(D(lg(q)),y); z=bootfit(D(lg(q)),y,G); print("  market alone: intercept %.3f slope %.3f"%tuple(b),"95%",np.percentile(z,[2.5,97.5],0).round(3).T.tolist())
for k in "AB":
    X=D(lg(q),lg(x[k])); b=fit(X,y); z=bootfit(X,y,G); print(f"  blend with {k}: intercept, price, model",b.round(3).tolist(),"95%",np.percentile(z,[2.5,97.5],0).round(3).T.tolist(),f"share of draws with model weight above 0: {(z[:,2]>0).mean():.3f}")
print("\nprice at other times, rows priced at 60, 30 and 5"); t=x[x.p60.notna()&x.p5.notna()]; yt,gt=t.y.to_numpy(),t["round"].to_numpy(); r={c:loo(D(lg(1/t[f'p{c}'])),yt,gt) for c in (60,30,5)}; print(f"  n {len(t)}; 60 minus 30 {ci(LL(yt,r[60])-LL(yt,r[30]),gt)}; 5 minus 30 {ci(LL(yt,r[5])-LL(yt,r[30]),gt)}")
def tab(key,name):
    print(f"\n{name}"); 
    for k,h in x.groupby(key,observed=True):
        i=h.index; print(f"  {str(k):16s} n {len(h):5d} scored {h.y.sum():4d} | price {h.mkt.sum():6.1f} A {h.A.sum():6.1f} B {h.B.sum():6.1f} | B minus market alone {ci(LL(y[i],x.B[i].to_numpy())-LL(y[i],m1[i]),G[i])} | blend minus market alone {ci(LL(y[i],x.blendB[i].to_numpy())-LL(y[i],m1[i]),G[i])}")
x["odds"]=pd.cut(x.p30,[1,3,5,8,12,20,1000]); x["age"]=pd.cut(x.age30,[-1,15,45,1e6],labels=["to 15 min","15-45 min","over 45 min"]); x["dis"]=pd.cut(np.log(x.B/x.alone),[-9,-.5,-.2,.2,.5,9],labels=["model far below","model below","within 20%","model above","model far above"])
for a,b in (("odds","by odds"),("position","by position"),("age","by age of the price"),("dis","by disagreement: B against the market alone (log ratio, cuts 0.2 and 0.5)")): tab(a,b)
print("\ndisagreement: scored / market alone expected / B expected"); print(x.groupby("dis",observed=True).agg(n=("y","size"),scored=("y","sum"),market_alone=("alone","sum"),B=("B","sum")).round(1).to_string())
print("rank correlation price~A, price~B",x[["mkt","A","B"]].corr("spearman").mkt.round(3).to_dict()); x.astype({c:str for c in ("odds","age","dis")}).to_parquet(B/f"baseline_{SE}.parquet",index=False)
