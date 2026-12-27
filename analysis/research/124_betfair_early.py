"""RESEARCH. Betfair study round 2, D (rules in docs/BETFAIR_PLAN.md): bet soon after the line-ups, at the first trade after the decision. Seasons 2021-22 to 2024-25."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent)); from betfair_lib import *
x=pd.read_parquet(B/"round2_dev.parquet"); assert x.season.max()=="2024-25"; s=pd.read_parquet(B/"scorer_prices.parquet",columns=K+["market","sel"],filters=[("season","<=","2024-25")]); x=x.merge(s,on=K,how="left",validate="1:1"); x=x[x.market.notna()].reset_index(drop=True)
t=pd.read_parquet(B/"ticks.parquet",filters=[("market","in",x.market.unique().tolist())]).sort_values("min",kind="stable")
LAD=np.unique(np.round(np.concatenate([np.arange(a,b,c) for a,b,c in ((1.01,2,.01),(2,3,.02),(3,4,.05),(4,6,.1),(6,10,.2),(10,20,.5),(20,30,1),(30,50,2),(50,100,5),(100,1000.1,10))]),2)); near=lambda p:np.abs(LAD[:,None]-np.asarray(p)[None]).argmin(0)
def ev(p,o,side): return np.where(side==1,p*(o-1)*.98-(1-p),(1-p)/(o-1)*.98-p)
def run(T,ticks=2,col="mod",thr=.03,seed=0,show=True):
    a=t[t["min"]<=-T].groupby(["market","sel"]).agg(pt=("price","last"),mt=("min","last")).reset_index(); n=t[(t["min"]>=-T+1)&(t["min"]<=-T+15)].groupby(["market","sel"]).agg(pn=("price","first"),mn=("min","first")).reset_index()
    z=x.merge(a,on=["market","sel"]).merge(n,on=["market","sel"],how="left"); z=z[z.p0.notna()&(z.pt/z.p0<8)&(z.p0/z.pt<8)].reset_index(drop=True); z["f"]=z["mod"] if col!="shuf" else z.groupby(["season","fixture","home"])["mod"].transform(lambda v:np.random.default_rng(seed).permutation(v.to_numpy()))
    q=lg(1/z.pt.to_numpy()); q9=np.where(z.p90.notna(),lg(1/z.p90.fillna(5).to_numpy()),q); c=lg(1/z.p0.to_numpy()); y=z.y.to_numpy(); ag=np.minimum(-T-z.mt.to_numpy(),60)/30; ag=np.abs(ag); X=D(q,q9-q,ag,q*ag) if col=="none" else D(z.f,q,q9-q,ag,z.f*ag,q*ag); fair=np.empty(len(z)); cl=np.empty(len(z)); mv=np.empty(len(z))
    for k in np.unique(z.season): j=(z.season==k).to_numpy(); mv[j]=X[j]@np.linalg.lstsq(X[~j],c[~j],rcond=None)[0]; w=fit(D(c[~j]),y[~j]); fair[j]=sg(D(mv[j])@w); cl[j]=sg(D(c[j])@w)
    i=near(z.pt); b,l=LAD[np.maximum(i-ticks,0)],LAD[np.minimum(i+ticks,len(LAD)-1)]; eb,el=ev(fair,b,1),ev(fair,l,-1); z["side"]=np.where(np.maximum(eb,el)<=thr,0,np.where(eb>=el,1,-1)); z["exp"]=np.maximum(eb,el); want=(z.side!=0).to_numpy(); o=z[want&z.pn.notna()].copy(); m=want&z.pn.notna().to_numpy()
    i=near(o.pn); o["odds"]=np.where(o.side==1,LAD[np.maximum(i-ticks,0)],LAD[np.minimum(i+ticks,len(LAD)-1)]); o["clv"]=ev(cl[m],o.odds.to_numpy(),o.side.to_numpy()); o["net"]=np.where(o.side==1,np.where(o.y==1,o.odds-1,-1.),np.where(o.y==1,-1.,1/(o.odds-1)))
    G=o.groupby(["season","fixture"]).net.transform("sum"); W=o.net.clip(lower=0).groupby([o.season,o.fixture]).transform("sum"); o["net"]-=np.where(G>0,.02*G*o.net.clip(lower=0)/W.where(W>0,1),0); return z,o,want.sum()
def rs(o,c,n=3000):
    a=o.groupby("gw")[c].agg(["sum","size"]).to_numpy(); j=np.random.default_rng(0).integers(0,len(a),(n,len(a))); r=a[j,0].sum(1)/a[j,1].sum(1); return f"{o[c].mean():+6.1%} ({np.percentile(r,2.5):+.1%}, {np.percentile(r,97.5):+.1%})"
line=lambda n,o,w=None:print(f"  {n:34s} bets {len(o):5d}"+(f" of {w}" if w else "")+(f"  at closing price {rs(o,'clv')}   real {rs(o,'net')}  profit {o.net.sum():+.1f}" if len(o)>30 else "  too few"))
z,M,w=run(55); print(f"decision at 55 min: {len(z)} priced starters, median age of price {(-55-z.mt).median():.0f} min"); print("\nMAIN"); line("model, 2 ticks",M,w)
for n,c in (("control, no model","none"),("placebo, model shuffled","shuf")): _,o,w=run(55,col=c); line(n,o,w)
print("\ndiagnosis"); [line(f"{T} min, {k} ticks",*run(T,k)[1:]) for T in (55,45,30) for k in (0,1,2)]
for c in ("season","side","position"): [line(f"main, {c} {k}",o) for k,o in M.groupby(c)]
for n,k in (("price under 5 min old",-55-M.mt<=5),("price over 15 min old",-55-M.mt>15)): line(n,M[k])
i=M.pn/M.pt; print("  next trade against decision price, moved our way:",f"{((i<1)&(M.side==1)|(i>1)&(M.side==-1)).mean():.0%}, against {((i>1)&(M.side==1)|(i<1)&(M.side==-1)).mean():.0%}"); line("without the 5 best results",M.sort_values("net").iloc[:-5]); M.to_parquet(B/"early_dev.parquet",index=False)
