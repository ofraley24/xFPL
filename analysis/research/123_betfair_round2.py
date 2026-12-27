"""RESEARCH. Betfair study round 2, A to C (rules in docs/BETFAIR_PLAN.md): price moves, when the price is weakest, new signals given price and model. Seasons 2021-22 to 2024-25."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent)); from betfair_lib import *
CUT=[60,45,30,15,5,0]; flt=[("season","<=","2024-25"),("season",">=","2021-22")]
x=pd.read_parquet(B/"adjusted_dev.parquet"); x=x[x.season>="2021-22"].drop(columns=[c for c in x if c in("lam_bf30","market")]); s=pd.read_parquet(B/"scorer_prices.parquet",filters=flt); assert s.season.max()=="2024-25"
t=pd.read_parquet(B/"ticks.parquet",filters=[("market","in",s.market.unique().tolist())]); w=t[(t["min"]>=-90)&(t["min"]<=0)].groupby(["market","sel"]).price.median().rename("med"); s=s.merge(w,on=["market","sel"],how="left")
bad=0
for c in [90]+CUT: k=(s[f"p{c}"]/s.med>3)|(s.med/s[f"p{c}"]>3); bad+=int(k.sum()); s.loc[k,f"p{c}"]=np.nan
u=t[(t["min"]<=-30)&(t["min"]>-60)].groupby(["market","sel"]).price.agg(lambda v:np.exp(np.log(v.tail(5)).mean())).rename("avg30"); s=s.merge(u,on=["market","sel"],how="left"); s["avg30"]=s.avg30.fillna(s.p30)
x=x.merge(s[K+["med","avg30"]+[f"{a}{c}" for c in [90]+CUT for a in("p","age")]],on=K,how="left",validate="1:1"); print(f"starters {len(x)}, false prices dropped {bad}")
m=pd.read_parquet(B/"match_prices.parquet",filters=flt).pivot_table(index=["season","fixture"],columns="cut",values=["lam_h","lam_a"])
for c in (60,30): h=pd.DataFrame({"season":m.index.get_level_values(0),"fixture":m.index.get_level_values(1),"H":m[("lam_h",c)].to_numpy(),"A":m[("lam_a",c)].to_numpy()}); x=x.merge(h,on=["season","fixture"],how="left"); x[f"T{c}"]=np.where(x.home,x.H,x.A); x=x.drop(columns=["H","A"])
x["M"]=x.M*x.lam_pre/x.lam; x["mod"]=lg(P(x.M)); [x.__setitem__(f"q{c}",lg(1/x[f"p{c}"])) for c in CUT]; x["qa"]=lg(1/x.avg30); y,g,se=x.y.to_numpy(),x.gw.to_numpy(),x.season.to_numpy()
rng=np.random.default_rng(0); x["shuf"]=x.groupby(["season","fixture","home"])["mod"].transform(lambda v:rng.permutation(v.to_numpy()))
def ols(X,z,g):
    b=np.linalg.lstsq(X,z,rcond=None)[0]; e=z-X@b; q,i=np.unique(g,return_inverse=True); S=np.zeros((len(q),X.shape[1])); np.add.at(S,i,X*e[:,None]); A=np.linalg.inv(X.T@X); return b,np.sqrt(np.diag(A@(S.T@S)@A))
print("\nA. move from t to the last price (logit): coefficient of model (z), given the price at t and the two before it")
for c,pr in ((60,[90]),(45,[60]),(30,[45,60]),(15,[30,45]),(5,[15,30])):
    x["q90"]=lg(1/x.p90); k=(x[[f"q{c}","q0"]+[f"q{a}" for a in pr]].notna().all(axis=1)&(x.age0<c)).to_numpy(); z=x[k]; o=[]
    for v in ("mod","shuf"): b,sd=ols(D(z[v],z[f"q{c}"],*[z[f"q{a}"] for a in pr]),(z.q0-z[f"q{c}"]).to_numpy(),g[k]); o.append(f"{v} {b[1]:+.4f} (z {b[1]/sd[1]:+.1f})")
    X=D(z["mod"],z[f"q{c}"],*[z[f"q{a}"] for a in pr]); r=[]
    for n in np.unique(se[k]): j=se[k]==n; f=np.linalg.lstsq(X[~j],(z.q0-z[f"q{c}"])[~j],rcond=None)[0]; r.append(np.corrcoef(X[j]@f,(z.q0-z[f"q{c}"])[j])[0,1])
    print(f"  from {c:2d}: n {k.sum():5d}  {'  '.join(o)}   typical move {np.abs(z.q0-z[f'q{c}']).median():.3f}  out-of-season correlation {np.round(r,2)}")
print("\nB. blend minus price alone, by time, same starters"); k=x[[f"q{c}" for c in CUT]].notna().all(axis=1).to_numpy(); ref=None
for c in CUT:
    q=x[f"q{c}"].to_numpy()[k]; a=LL(y[k],loo(D(q),y[k],se[k])); b=LL(y[k],loo(D(q,x["mod"].to_numpy()[k]),y[k],se[k])); f=fit(D(q,x["mod"].to_numpy()[k]),y[k]); ref=a if ref is None else ref
    print(f"  {c:2d} min n {k.sum()}  price alone vs price at 60 {F(ci(a-ref,g[k]))}   blend gain {F(ci(b-a,g[k]))}   weights {f[1]:.2f} {f[2]:.2f}")
print("\nC. signals added to the blend at 30 minutes"); lam=lambda c:-np.log1p(-1/x[f"p{c}"]); tm=[x.season,x.fixture,x.home]; imp=lam(30).groupby(tm).transform("sum"); cov=x.p30.notna().groupby(tm).transform("sum")
ag=np.minimum(x.age30,60)/30; msum=x.M.groupby(tm).transform("sum")
x["gap"]=np.log(x.lam_pre/imp)-np.log(msum/(x.M.where(x.p30.notna()).groupby(tm).transform("sum")))                       # allow for starters without a price
C={"move since 60":x.q30-x.q60,"move since 45":x.q30-x.q45,"match odds against scorer prices":x.gap,"gap times price age":x.gap*ag,"model gap times price age":(x["mod"]-x.q30)*ag,"average of last trades":x.qa-x.q30}
def boot99(d,g): q,i=np.unique(g,return_inverse=True); v=np.bincount(i,d); r=v[np.random.default_rng(3).integers(0,len(q),(6000,len(q)))].sum(1); return np.percentile(r,[.5,99.5])
for n,v in C.items():
    v=v.replace([np.inf,-np.inf],np.nan); k=(x.q30.notna()&v.notna()).to_numpy(); q,o,v=x.q30.to_numpy()[k],x["mod"].to_numpy()[k],v.to_numpy()[k]; a=LL(y[k],loo(D(q,o),y[k],se[k])); d=LL(y[k],loo(D(q,o,v),y[k],se[k]))-a; e=pd.Series(d).groupby(se[k]).sum(); l,h=boot99(d,g[k]); print(f"  {n:34s} n {k.sum()}  {d.sum():+5.1f} (99% {l:+.1f}, {h:+.1f})  by season {e.round(1).tolist()}  coefficient {fit(D(q,o,v),y[k])[3]:+.2f}  {'KEEP' if l>0 and (e>0).sum()>=3 else ''}")
print("  team goals: match odds / scorer prices, median",round(float(np.exp(x.gap).median()),3),"sd of log",round(float(x.gap.std()),3)); x.drop(columns=["shuf"]).to_parquet(B/"round2_dev.parquet",index=False)
