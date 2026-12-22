"""Defensive contributions: which training rows? 2025-26 scored in blocks; each block uses only earlier gameweeks. Hit = threshold reached, given actual minutes (rate model only)."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd
from scipy.optimize import minimize; from scipy.special import gammaln, digamma; from scipy.stats import nbinom
X13=L.mod("x13","analysis/13_xp_model.py")
d=L.master("2025-26"); d=d[(d.minutes>0)&(d.position!="GKP")&d.tackles.notna()&d.recoveries.notna()].copy()
if "e" not in d: d["e"]=d.minutes/90
cb=d.clearances_blocks_interceptions+d.tackles; d["y"]=np.where(d.position=="DEF",cb,cb+d.recoveries).astype(float); d["thr"]=np.where(d.position=="DEF",10,12); d["hit"]=(d.y>=d.thr).astype(int)
# opponent effect: DC actions per 90 made against this opponent in the season so far, relative to position average (shrunk; earlier rounds only)
g=pd.read_parquet(L.S/"fpl_pm.parquet",columns=["season","fixture","was_home","team_id"]).dropna(); g["was_home"]=~g.was_home.astype(bool); g=g.drop_duplicates(["season","fixture","was_home"]); d["was_home"]=d.was_home.astype(bool)
d=d.reset_index().merge(g.rename(columns={"team_id":"opp"}),on=["season","fixture","was_home"],how="left").set_index("index"); opp="opp"; assert d.opp.notna().all()
avg=d.groupby(["season","position"]).apply(lambda g:g.y.sum()/g.e.sum()).rename("ra").reset_index(); d=d.reset_index().merge(avg,on=["season","position"],how="left").set_index("index"); d["ex"]=d.e*d.groupby("position").ra.transform("mean")
o=d.groupby(["season",opp,"round"],as_index=False)[["y","ex"]].sum().sort_values("round"); g=o.groupby(["season",opp]); o["cy"],o["cx"]=g.y.cumsum()-o.y,g.ex.cumsum()-o.ex
o["opp_dc"]=np.log((o.cy+600)/(o.cx+600)); d=d.reset_index().merge(o[["season",opp,"round","opp_dc"]],on=["season",opp,"round"],how="left").set_index("index")
def nll(p,X,y,off,w):
    b,a=p[:-1],np.exp(p[-1]); mu=np.exp(np.clip(X@b+off,-20,6)); r=1/a
    f=-(w*(gammaln(y+r)-gammaln(r)+r*np.log(r/(r+mu))+y*np.log(mu/(r+mu)))).sum()
    gm=w*(y-mu)/(1+a*mu); dr=w*(digamma(y+r)-digamma(r)+np.log(r/(r+mu))+1-(r+y)/(r+mu)); return f,np.r_[-(X.T@gm),(dr*r).sum()]
def run(tr,te,w,extra=(),k=5,perpos=False):
    pri=(tr.y*w).groupby(tr.position).sum()/(tr.e*w).groupby(tr.position).sum(); pr={q:pri.get(q,1.) for q in ("DEF","MID","FWD")}
    def des(a):
        q=a.position.map(pr).to_numpy(float); n=np.where(a.position=="DEF",a.L365_f_cbit,a.L365_f_cbirt); lm=np.log(a.e)
        c=[np.ones(len(a)),a.position=="MID",a.position=="FWD",np.log((n+q*k)/(a.L365_f_min_dc/90+k)),a.log_lamf,a.log_lama,a.home,lm]+[a[x] for x in extra]
        return np.column_stack([np.asarray(v,float) for v in c]),lm.to_numpy()
    out=np.zeros(len(te)); mu=np.zeros(len(te))
    for ps in ([["DEF"],["MID","FWD"]] if perpos else [["DEF","MID","FWD"]]):
        a,b=tr.position.isin(ps).to_numpy(),te.position.isin(ps).to_numpy(); X,o1=des(tr[a]); Z,o2=des(te[b]); keep=X.std(0)>0; keep[0]=True
        s=minimize(nll,np.zeros(keep.sum()+1),args=(X[:,keep],tr.y[a].to_numpy(),o1,w[a]/w[a].mean()),jac=True,method="L-BFGS-B",options={"maxiter":500}).x
        m=np.exp(Z[:,keep]@s[:-1]+o2); r=np.exp(-s[-1]); out[b]=nbinom.sf(te.thr[b]-1,r,r/(r+m)); mu[b]=m
    return out,mu
new=(d.season=="2025-26"); R=[]
for a,b in ((9,13),(14,18),(19,23),(24,28),(29,33),(34,38)):
    te=d[new&d["round"].between(a,b)]; old,cur=d[~new],d[new&(d["round"]<a)]; al=pd.concat([old,cur]); wt=lambda z:np.r_[np.ones(len(old)),np.full(len(cur),float(z))]
    V={"2016-19 only":(old,np.ones(len(old)),{}),"pooled equally (live rule)":(al,wt(1),{}),"2025-26 x5":(al,wt(5),{}),"2025-26 x20":(al,wt(20),{}),"2025-26 only":(cur,np.ones(len(cur)),{}),
       "2025-26 only, per position":(cur,np.ones(len(cur)),{"perpos":True}),"2025-26 only, opponent":(cur,np.ones(len(cur)),{"extra":("opp_dc",)}),"x20, opponent":(al,wt(20),{"extra":("opp_dc",)}),"x20, per position":(al,wt(20),{"perpos":True}),"2025-26 only, k=2":(cur,np.ones(len(cur)),{"k":2}),"2025-26 only, k=10":(cur,np.ones(len(cur)),{"k":10})}
    for n,(t,w,kw) in V.items():
        p,m=run(t,te,w,**kw); R.append(te[["round","fixture","position","started","hit","y"]].assign(v=n,p=np.clip(p,1e-5,1-1e-5),mu=m,blk=a))
R=pd.concat(R); R["ll"]=-np.where(R.hit==1,np.log(R.p),np.log(1-R.p)); S=R[R.started==1]
T=S.groupby("v",sort=False).agg(ll=("ll","mean"),brier=("p",lambda x:((x-S.loc[x.index,"hit"].to_numpy()[:len(x)])**2).mean() if False else np.nan)); T["brier"]=S.assign(b=(S.p-S.hit)**2).groupby("v").b.mean()
for q in ("DEF","MID","FWD"): z=S[S.position==q].groupby("v"); T["act/pred "+q]=z.hit.sum()/z.p.sum()
base=S[S.v=="pooled equally (live rule)"]; T["blocks better"]=[(S[S.v==n].groupby("blk").ll.mean()<base.groupby("blk").ll.mean()).sum() for n in T.index]
fx=base.fixture.to_numpy(); u,i=np.unique(fx,return_inverse=True); rg=np.random.default_rng(0).integers(0,len(u),(1000,len(u)))
for n in T.index:
    q=np.bincount(i,S[S.v==n].ll.to_numpy()-base.ll.to_numpy()); c=np.bincount(i); z=q[rg].sum(1)/c[rg].sum(1); T.loc[n,["d","lo","hi"]]=[q.sum()/c.sum(),*np.percentile(z,[2.5,97.5])]
pd.set_option("display.width",250); print(len(base)); print(T.round(4).to_string())
