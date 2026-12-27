"""RESEARCH. Betting simulation on the development seasons (rules in the log of docs/BETFAIR_PLAN.md, 2026-12-27). Last traded prices: it cannot show a bet was available."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent)); from betfair_lib import *
x=pd.read_parquet(B/"choice_dev.parquet"); assert x.season.max()=="2024-25"
LAD=np.round(np.concatenate([np.arange(a,b,s) for a,b,s in ((1.01,2,.01),(2,3,.02),(3,4,.05),(4,6,.1),(6,10,.2),(10,20,.5),(20,30,1),(30,50,2),(50,100,5),(100,1000.1,10))]),2); LAD=np.unique(LAD)
i=np.abs(LAD[:,None]-x.p30.to_numpy()[None]).argmin(0); print("last trades on the price ladder:",f"{(np.abs(LAD[i]-x.p30)<.006).mean():.4f}"); assert len(LAD)==350
def bets(p,ticks,com,thr=.03):
    p=np.asarray(p); b,l=LAD[np.maximum(i-ticks,0)],LAD[np.minimum(i+ticks,len(LAD)-1)]
    eb=p*(b-1)*(1-com)-(1-p); el=(1-p)/(l-1)*(1-com)-p; side=np.where(np.maximum(eb,el)<=thr,0,np.where(eb>=el,1,-1)); k=side!=0; y=x.y.to_numpy()
    g=np.where(side==1,np.where(y==1,b-1,-1.),np.where(y==1,-1.,1/(l-1))); o=x.loc[k,["season","round","gw","fixture","position","p30","age30"]].assign(side=side[k],gross=g[k],exp=np.maximum(eb,el)[k],odds=np.where(side==1,b,l)[k]).reset_index(drop=True)
    n=o.groupby(["season","fixture"]).gross.transform("sum"); w=o.gross.clip(lower=0); W=w.groupby([o.season,o.fixture]).transform("sum"); o["net"]=o.gross-np.where(n>0,com*n*w/W.where(W>0,1),0); return o     # commission shared over the winning bets
def roi(o,n=4000,seed=0):
    if len(o)<20: return f"{len(o):5d} bets, too few"
    a=o.groupby("gw").net.agg(["sum","size"]).to_numpy(); j=np.random.default_rng(seed).integers(0,len(a),(n,len(a))); r=a[j,0].sum(1)/a[j,1].sum(1); return f"{len(o):5d} bets  return {o.net.mean():+6.1%} ({np.percentile(r,2.5):+.1%}, {np.percentile(r,97.5):+.1%})  profit {o.net.sum():+7.1f}  expected {o.exp.mean():+.1%}"
M=bets(x.blend,2,.02); C=bets(x.alone,2,.02)
print("\nMAIN CASE, blend, 2% commission, 2 ticks:",roi(M)); print("CONTROL, market alone, same rule:       ",roi(C))
G=np.unique(x.gw); f=lambda o:o.groupby("gw").net.agg(["sum","size"]).reindex(G,fill_value=0).to_numpy(); a,c=f(M),f(C); j=np.random.default_rng(0).integers(0,len(G),(4000,len(G))); r=a[j,0].sum(1)/a[j,1].sum(1)-c[j,0].sum(1)/np.maximum(c[j,1].sum(1),1); print(f"  blend minus control, return: {M.net.mean()-C.net.mean():+.1%} ({np.percentile(r,2.5):+.1%}, {np.percentile(r,97.5):+.1%})")
print("\nby commission and ticks")
for com in (.02,.05):
    for t in (0,1,2,3): print(f"  {com:.0%} {t} ticks  blend {roi(bets(x.blend,t,com))}\n              control {roi(bets(x.alone,t,com))}")
print("\nmain case, diagnosis")
for n,o in (("blend",M),("control",C)):
    print(n); [print(f"  {'back' if s==1 else 'lay':8s}",roi(q)) for s,q in o.groupby("side")]; [print("  "+s,roi(q)) for s,q in o.groupby("season")]
    for s,q in o.groupby("side"): [print(f"  {'back' if s==1 else 'lay'} last trade {k}",roi(h)) for k,h in q.groupby(pd.cut(q.p30,[1,3,5,8,12,20,1000]),observed=True)]
print("  blend, price traded in the last 30 min",roi(M[M.age30<=30])); print("  blend, bets the control does not make (either side)",roi(M.merge(C[["season","fixture","p30","side"]].assign(z=1).drop_duplicates(),on=["season","fixture","p30","side"],how="left").query("z!=z")))
M.to_parquet(B/"bets_dev.parquet",index=False)
