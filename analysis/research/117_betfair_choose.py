"""RESEARCH. Choice of the version for step 3 (rule in the log of docs/BETFAIR_PLAN.md): B or adjusted, blended with the 30-minute price, 2021-22 to 2024-25."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent)); from betfair_lib import *
x=pd.read_parquet(B/"adjusted_dev.parquet"); s=pd.read_parquet(B/"scorer_prices.parquet",columns=K+["p30","age30","p5"],filters=[("season","<=","2024-25")]); x=x[x.season>="2021-22"].merge(s,on=K,how="left",validate="1:1"); u=x[x.p30.isna()]; x=x[x.p30.notna()].reset_index(drop=True)
y,g,se=x.y.to_numpy(),x.gw.to_numpy(),x.season.to_numpy(); q=lg(1/x.p30.to_numpy()); V={"B":lg(P(x.base)),"adjusted":lg(P(x.M))}; new=se<"2024-25"
print("priced starters",x.groupby("season").size().to_dict(),"scored",y.sum(),"price",round((1/x.p30).sum()),"B",round(P(x.base).sum()),"adjusted",round(P(x.M).sum())," | no price",len(u),"scored",u.y.sum(),"B",round(P(u.base).sum()))
a=loo(D(q),y,se); bl={k:loo(D(q,v),y,se) for k,v in V.items()}; one={k:sg(v) for k,v in V.items()}; L0=LL(y,a)
def row(n,d): print(f"  {n:34s} {F(ci(d,g))}   by season "+" ".join(f"{k[2:]} {v:+.1f}" for k,v in pd.Series(d).groupby(se).sum().items())+f"   three new {F(ci(d[new],g[new]))}")
print("log-likelihood minus market alone"); row("raw price",LL(y,sg(q))-L0)
for k in V: row(k+" alone",LL(y,one[k])-L0); row("blend with "+k,LL(y,bl[k])-L0)
d=LL(y,bl["adjusted"])-LL(y,bl["B"]); print("choice"); row("blend adjusted minus blend B",d); c="adjusted" if d.sum()>0 else "B"; print("  chosen:",c)
uq=np.unique(g); ix=[np.flatnonzero(g==k) for k in uq]; r=np.random.default_rng(2)
for k,v in V.items():
    X=D(q,v); z=np.array([fit(X[j],y[j]) for j in (np.concatenate([ix[i] for i in r.integers(0,len(uq),len(uq))]) for _ in range(400))]); print(f"  {k}: intercept, price, model",fit(X,y).round(3).tolist(),"95%",np.percentile(z,[2.5,97.5],0).round(2).T.tolist(),"| model weight by season",[round(fit(X[se==t],y[se==t])[2],2) for t in np.unique(se)])
print("  market alone",fit(D(q),y).round(3).tolist())
b=LL(y,bl[c])-L0; m,lo,hi=ci(b,g); sd=(hi-lo)/3.92; print(f"\nchance that one season shows an interval above zero, if the true gain is the average here: {float((np.random.default_rng(0).normal(m/4,sd/2,100000)>1.96*sd/2).mean()):.0%}")
x["blend"],x["alone"]=bl[c],a; x["odds"]=pd.cut(x.p30,[1,3,5,8,12,20,1000]).astype(str); x["ratio"]=pd.cut(x.blend/x.alone,[0,.8,.9,1.1,1.2,9]).astype(str)
for key in ("odds","position","ratio"):
    print(f"\nby {key} (diagnosis only): scored, raw price, market alone, blend, gain")
    for k in sorted(x[key].unique(),key=lambda s:float(s[1:].split(",")[0]) if s[0]=="(" else 0): h=x[x[key]==k]; print(f"  {k:14s} n {len(h):5d}  {h.y.sum():5d} {(1/h.p30).sum():7.1f} {h.alone.sum():7.1f} {h.blend.sum():7.1f}   {F(ci(b[h.index],g[h.index]))}")
x.to_parquet(B/"choice_dev.parquet",index=False)
