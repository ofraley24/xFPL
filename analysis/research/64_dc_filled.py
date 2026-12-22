"""60_dc.py with 2024-25 filled in from 63_dc_fill.py (counts and 365-day player history). Defensive contributions: which training rows? 2025-26 scored in blocks; each block uses only earlier gameweeks. Hit = threshold reached, given actual minutes (rate model only)."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd
from scipy.optimize import minimize; from scipy.special import gammaln, digamma; from scipy.stats import nbinom
X13=L.mod("x13","analysis/13_xp_model.py")
d=L.master("2025-26"); d=d[(d.minutes>0)&(d.position!="GKP")].copy()
if "e" not in d: d["e"]=d.minutes/90
C3=["clearances_blocks_interceptions","tackles","recoveries"]
f=pd.read_parquet(L.R/"dc_join_2024-25.parquet"); f=f[f.ok][L.KEY+["cbi_ci","t_all","rec"]]; d=d.merge(f,on=L.KEY,how="left")
for c,k in zip(C3,("cbi_ci","t_all","rec")): d[c]=d[c].fillna(d[k])
h=d[C3].notna().all(axis=1); V3=np.column_stack([(d.clearances_blocks_interceptions+d.tackles),(d[C3].sum(axis=1)),d.minutes])*h.to_numpy()[:,None]; V3=np.nan_to_num(V3.astype(float))
B1=L.mod("b1","analysis/01_build_scorer_assist_dataset.py"); d["V0"],d["V1"],d["V2"]=V3.T; d=d.sort_values(["code","kickoff_time","fixture"]).reset_index(drop=True); h=d[C3].notna().all(axis=1)
day=((d.kickoff_time-pd.Timestamp("2010-01-01")).dt.total_seconds()/86400).to_numpy(); out,_,_=B1.decayed_pre(d.code.to_numpy(np.int64),day,d[["V0","V1","V2"]].to_numpy(float),365.)
g=d.groupby(["code","season","round"],sort=False); later=(g.cumcount()>0).to_numpy(); fc=.5**((d.kickoff_time-g.kickoff_time.transform("first")).dt.total_seconds().to_numpy()/86400/365)
for j in range(3): z=pd.Series(out[:,j]); fst=z.groupby([d.code,d.season,d["round"]]).transform("first").to_numpy(); out[:,j]=np.where(later,fst*fc,out[:,j])
F3=["L365_f_cbit","L365_f_cbirt","L365_f_min_dc"]; old365=d[F3].to_numpy(float).copy()
for q in ("2017-18","2018-19"): z=(d.season==q).to_numpy(); print("feature rebuild check",q,"max abs diff",np.abs(out[z]-old365[z]).max(0).round(6),"mean",np.abs(out[z]-old365[z]).mean(0).round(6))
for k,c in enumerate(F3): d["o_"+c]=d[c]; d[c]=out[:,k]
d=d[h].reset_index(drop=True)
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
def run(tr,te,w,extra=(),k=5,perpos=False,oldf=False):
    if oldf: tr,te=[z.assign(**{c:z['o_'+c] for c in F3}) for z in (tr,te)]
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
new=(d.season=="2025-26"); R=[]; ones=lambda z:np.ones(len(z))
for a,b in ((1,4),(5,8),(9,13),(14,18),(19,23),(24,28),(29,33),(34,38)):
    te=d[new&d["round"].between(a,b)]; old,mid,cur=d[d.season<"2019-20"],d[d.season=="2024-25"],d[new&(d["round"]<a)]; al,oc,mc=pd.concat([old,mid,cur]),pd.concat([old,cur]),pd.concat([mid,cur])
    w=lambda z:np.r_[np.full(len(old),1./z),ones(mc)]
    V={"live (no 2024-25)":(oc,ones(oc),{"oldf":True}),"history only":(oc,ones(oc),{}),"+2024-25 equal":(al,ones(al),{}),"+2024-25, old x0.2":(al,w(5),{}),"+2024-25, old x0.05":(al,w(20),{}),"2024-25 on only":(mc,ones(mc),{}),
       "2024-25 on, per position":(mc,ones(mc),{"perpos":True}),"2024-25 on, opponent":(mc,ones(mc),{"extra":("opp_dc",)}),"2024-25 on, per pos + opp":(mc,ones(mc),{"perpos":True,"extra":("opp_dc",)}),"2024-25 on, k=3":(mc,ones(mc),{"k":3}),"2024-25 on, k=10":(mc,ones(mc),{"k":10})}
    for n,(t,wt,kw) in V.items():
        p,m=run(t,te,wt,**kw); R.append(te[["round","fixture","position","started","hit","y"]].assign(v=n,p=np.clip(p,1e-5,1-1e-5),mu=m,blk=a))
R=pd.concat(R); R["ll"]=-np.where(R.hit==1,np.log(R.p),np.log(1-R.p)); S=R[R.started==1]
T=S.groupby("v",sort=False).agg(ll=("ll","mean"),brier=("p",lambda x:((x-S.loc[x.index,"hit"].to_numpy()[:len(x)])**2).mean() if False else np.nan)); T["brier"]=S.assign(b=(S.p-S.hit)**2).groupby("v").b.mean()
for q in ("DEF","MID","FWD"): z=S[S.position==q].groupby("v"); T["act/pred "+q]=z.hit.sum()/z.p.sum()
base=S[S.v=="live (no 2024-25)"]; T["blocks better"]=[(S[S.v==n].groupby("blk").ll.mean()<base.groupby("blk").ll.mean()).sum() for n in T.index]
fx=base.fixture.to_numpy(); u,i=np.unique(fx,return_inverse=True); rg=np.random.default_rng(0).integers(0,len(u),(1000,len(u)))
for n in T.index:
    q=np.bincount(i,S[S.v==n].ll.to_numpy()-base.ll.to_numpy()); c=np.bincount(i); z=q[rg].sum(1)/c[rg].sum(1); T.loc[n,["d","lo","hi"]]=[q.sum()/c.sum(),*np.percentile(z,[2.5,97.5])]
pd.set_option("display.width",250); print(len(base)); print(T.round(4).to_string())

print((S.pivot_table(index="v",columns="blk",values="ll",sort=False)).round(4).to_string())
for q in ("DEF","MID"): print(q,S[S.position==q].groupby("v",sort=False).apply(lambda g:pd.Series({"ll":g.ll.mean(),"corr":np.corrcoef(g.p,g.hit)[0,1]})).round(4).T.to_string())
