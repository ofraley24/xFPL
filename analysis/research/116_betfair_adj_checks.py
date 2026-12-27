"""RESEARCH. Checks added AFTER seeing 115 (step 2 of docs/BETFAIR_PLAN.md): do the adjustments lower what the model adds to the price, and where does S come from? To 2024-25."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent)); from betfair_lib import *; from scipy.optimize import minimize_scalar
x=pd.read_parquet(B/"adjusted_dev.parquet"); z=x[x.season!="2020-21"].reset_index(drop=True); y=price(x[x.season=="2024-25"].reset_index(drop=True)); y=y[y.p30.notna()].reset_index(drop=True)
print("M minus P, exact:",[round(v,3) for v in ci(LL(z.y,P(z.M))-LL(z.y,P(z.P)),z.gw,20000)]); compare(z,"M","base","all three minus base")
t,k,q=y.y.to_numpy(),y["round"].to_numpy(),lg(1/y.p30.to_numpy()); bl={g:loo(D(q,lg(P(y[g]))),t,k) for g in ("base","S","P","M")}; a=loo(D(q),t,k)
print("\n2024-25, priced starters, paired"); [print(f"  {g} minus base: blends {F(ci(LL(t,bl[g])-LL(t,bl['base']),k))}   models alone {F(ci(LL(t,P(y[g]))-LL(t,P(y.base)),k))}") for g in ("S","P","M")]
print("  correlation with logit(price):",{g:round(np.corrcoef(q,lg(P(y[g])))[0,1],4) for g in bl})
b2=loo(D(q,lg(P(y.base)),lg(P(y.M))),t,k); print("  price + base + adjusted, minus price + base",F(ci(LL(t,b2)-LL(t,bl["base"]),k)),"weights",fit(D(q,lg(P(y.base)),lg(P(y.M))),t).round(2).tolist())
for n,lam in (("late team goals (as run)",x.lam),("pre-deadline team goals: only the XI is new",x.lam_pre)):
    tid=x.groupby(["season","fixture","home"]).ngroup().to_numpy(); r=np.log(lam/np.bincount(tid,x.base)[tid]).to_numpy(); g=x.base.to_numpy(); Y=x.goals_scored.to_numpy(); o=g.copy()
    for s in SE[1:]:
        m=(x.season<s).to_numpy(); mu=np.average(r[m],weights=g[m]); w=minimize_scalar(lambda w:-(Y[m]*w*(r[m]-mu)-g[m]*np.exp(w*(r[m]-mu))).sum(),bounds=(-2,3),method="bounded").x; c=(x.season==s).to_numpy(); o[c]=g[c]*np.exp(w*(r[c]-mu))
    x["o"]=o; compare(x[x.season!="2020-21"].reset_index(drop=True),"o","base","S with "+n)
s1,s0=LL(y.y,P(y.S)),LL(y.y,P(y.base)); y["fifth"]=pd.qcut(y.z_S,5,labels=False); print("\n2024-25 S minus base by fifth of z",(s1-s0).groupby(y.fifth.to_numpy()).sum().round(1).tolist() if hasattr(s1-s0,'groupby') else pd.Series(s1-s0).groupby(y.fifth).sum().round(1).tolist())
