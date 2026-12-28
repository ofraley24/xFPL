"""Would the goals model have made money on anytime-scorer prices? Decisions use only what was known 24 h before the FPL deadline.
Stake 1 on every priced outfield player whose model edge p*price-1 exceeds a threshold. Void if he does not play; a substitute appearance counts.
p = P(scores | plays): start and substitute rates weighted by the pre-deadline chances of each (version A availability).
PRIMARY (set before running): model v2 (no own-match odds), best price across books, edge > 5%, 2025-26."""
import sys,json,glob; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import importlib.util as u, lib_player as L, numpy as np, pandas as pd
R=L.R; rng=np.random.default_rng(0); SE=["2024-25","2025-26"]
b=pd.read_parquet(R/"props_books.parquet"); b=b[b.mkt=="g"].assign(price=lambda d:1/d.ip)
B=b.groupby(L.KEY).agg(best=("price","max"),med=("price","median"),nb=("price","size")).reset_index()
def load(name):
    X=[]
    for s in SE:
        w=pd.concat([pd.read_parquet(q) for q in glob.glob(str(R/f"goals_{name}_{s}_*.parquet"))]); a=pd.read_parquet(R/f"tmf_{s}.parquet").drop(columns="round"); g=L.master("2025-26"); g=g[g.season==s][L.KEY+["goals_scored"]]
        X.append(w.merge(a,on=L.KEY).merge(g,on=L.KEY))
    x=pd.concat(X).merge(B,on=L.KEY); x=x[(x.position!="GKP")&(x.nb_learn_s+x.nb_learn_u>.02)]; ps=x.nb_learn_s/(x.nb_learn_s+x.nb_learn_u)
    x["p"]=ps*-np.expm1(-x.e_goals_start)+(1-ps)*-np.expm1(-x.e_goals_sub); x["win"]=(x.goals_scored>0).astype(float); x["play"]=x.minutes>0; return x.reset_index(drop=True)
def bets(z,price,t,p="p"):
    q=z[(z[p]*z[price]-1>t)&z.play]; r=np.where(q.win==1,q[price]-1,-1.); g=pd.Series(r,index=q.index).groupby([q.season,q["round"]]).agg(["sum","size"]).to_numpy()
    if len(g)<5: return None
    i=rng.integers(0,len(g),(4000,len(g))); v=g[i,0].sum(1)/g[i,1].sum(1); return len(q),r.sum()/len(q),*np.percentile(v,[2.5,97.5]),(v>0).mean(),(q[p]*q[price]).mean()-1,q.win.mean(),q[p].mean()
for name in ("v2","v2_odds"):
    x=load(name); pl=x[x.play]; print(f"\n=== goals model: {name}   priced players who played {len(pl)}"); 
    for s in SE:
        z=x[x.season==s]; q=z[z.play]; print(f"-- {s}: scorers {q.win.sum():.0f}, model expects {q.p.sum():.0f}, median price implies {(1/q.med).sum():.0f}; log loss model {-(q.win*np.log(q.p)+(1-q.win)*np.log(1-q.p)).mean():.4f}, price (scaled) ",end="")
        k=q.win.sum()/(1/q.med).sum(); m=(k/q.med).clip(1e-4,.95); print(f"{-(q.win*np.log(m)+(1-q.win)*np.log(1-m)).mean():.4f}")
        for price in ("best","med"):
            for t in (-9,0,.05,.1,.2,.3):
                r=bets(z,price,t)
                if r: print(f"   {price:4s} price, {'every player' if t==-9 else f'edge > {t:.0%}':12s} bets {r[0]:5d} return {r[1]:+.1%} (95% {r[2]:+.1%} to {r[3]:+.1%}) | claimed edge {r[5]:+.0%} | won {r[6]:.1%}, model said {r[7]:.1%}")
    x.to_parquet(R/f"bets_{name}.parquet",index=False)
