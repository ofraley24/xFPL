"""RESEARCH. Betfair study round 2, F (rules in docs/BETFAIR_PLAN.md): offer our own price after the line-ups and wait to be matched. Seasons 2021-22 to 2024-25."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent)); src=(Path(__file__).parent/"124_betfair_early.py").read_text(encoding="utf8"); exec(src.split("z,M,w=")[0])
def offers(T=55,end=5,need=.03,col="mod"):
    z,_,_=run(T,0,col=col,thr=-9); j=t[(t["min"]>=-T+1)&(t["min"]<=-end)].groupby(["market","sel"]).price.agg(hi="max",lo="min").reset_index(); z=z.drop(columns=["side","exp"]).merge(j,on=["market","sel"],how="left")
    a=t[t["min"]<=-T].groupby(["market","sel"]).agg(mt2=("min","last")).reset_index(); q=lg(1/z.pt.to_numpy()); q9=np.where(z.p90.notna(),lg(1/z.p90.fillna(5).to_numpy()),q); c=lg(1/z.p0.to_numpy()); y=z.y.to_numpy(); ag=np.abs(np.minimum(-T-z.mt.to_numpy(),60)/30); X=D(q,q9-q,ag,q*ag) if col=="none" else D(z.f,q,q9-q,ag,z.f*ag,q*ag); fair=np.empty(len(z)); cl=np.empty(len(z))
    for k in np.unique(z.season): i=(z.season==k).to_numpy(); b=np.linalg.lstsq(X[~i],c[~i],rcond=None)[0]; w=fit(D(c[~i]),y[~i]); fair[i]=sg(D(X[i]@b)@w); cl[i]=sg(D(c[i])@w)
    lb=1+((1-fair)+need)/(fair*.98); ll=1+(1-fair)*.98/(fair+need); ib=np.searchsorted(LAD,lb-1e-9); il=np.searchsorted(LAD,ll+1e-9)-1; O=[]
    for side,i,ok in ((1,np.minimum(ib,len(LAD)-1),z.hi),(-1,np.maximum(il,0),z.lo)):
        o=LAD[i]; m=((ok>o+1e-9) if side==1 else (ok<o-1e-9)).fillna(False).to_numpy()&(ib<len(LAD))&(il>=0); q_=z[m].copy(); q_["side"]=side; q_["odds"]=o[m]; q_["clv"]=ev(cl[m],o[m],side); q_["net"]=np.where(side==1,np.where(y[m]==1,o[m]-1,-1.),np.where(y[m]==1,-1.,1/(o[m]-1))); O.append(q_)
    o=pd.concat(O).reset_index(drop=True); G=o.groupby(["season","fixture"]).net.transform("sum"); W=o.net.clip(lower=0).groupby([o.season,o.fixture]).transform("sum"); o["net"]-=np.where(G>0,.02*G*o.net.clip(lower=0)/W.where(W>0,1),0); return z,o
if __name__=="__main__":
    z,M=offers(); print("starters with a price",len(z),"; offers made",2*len(z)); print("\nMAIN"); line("model, offers at 3%",M)
    for n,c in (("control, no model","none"),("placebo, model shuffled","shuf")): line(n,offers(col=c)[1])
    print("\ndiagnosis"); [line(f"from {T} min, wanting {n:.0%}",offers(T,5,n)[1]) for T in (55,45,30) for n in (.03,.06,.10)]
    for c in ("season","side","position"): [line(f"main, {c} {k}",o) for k,o in M.groupby(c)]
    line("without the 5 best results",M.sort_values("net").iloc[:-5]); M.to_parquet(B/"offers_dev.parquet",index=False)
