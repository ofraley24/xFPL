import pandas as pd, numpy as np, json
from scipy.optimize import minimize
rng=np.random.default_rng(11)
j=pd.read_pickle("bf_matched.pkl")
pred=pd.read_csv("club_state_predictions.csv")[["match_id","pH_M0rho","pD_M0rho","pA_M0rho","pD_M2L","pH_M2L","pA_M2L","pH_M3","pD_M3","pA_M3"]]
j=j.merge(pred,on="match_id",how="left")
print("start",len(j))
j=j[j.kdiff_h.abs()<1.5]; print("kickoff-aligned",len(j))
j=j[j.inplay_seen==1]; print("in-play seen (clean pre/post split)",len(j))
def prep(tag):
    P=j[[f"ltp_{tag}_home",f"ltp_{tag}_draw",f"ltp_{tag}_away"]].values
    ok=np.isfinite(P).all(1)&(P>1.01).all(1)
    q=1/P; ov=q.sum(1)
    return P,q,ov,ok
out={}
for tag in ("t45","close"):
    P,q,ov,ok=prep(tag)
    j[f"ov_{tag}"]=ov; j[f"ok_{tag}"]=ok&(ov>0.97)&(ov<1.08)
    print(tag,"usable",j[f"ok_{tag}"].sum(),"overround median",np.nanmedian(ov[ok]))
    # proportional devig and power/Shin-lite (power method) devig
    pr=q/ov[:,None]
    def power(qrow):
        f=lambda k:(qrow**k).sum()-1
        lo,hi=0.5,3.0
        for _ in range(60):
            mid=(lo+hi)/2
            if f(mid)>0: lo=mid
            else: hi=mid
        return qrow**((lo+hi)/2)
    pw=np.array([power(r) if o else [np.nan]*3 for r,o in zip(q,ok)])
    for k,n in enumerate("HDA"):
        j[f"m{n}_{tag}"]=pr[:,k]; j[f"w{n}_{tag}"]=pw[:,k]
y=np.where(j.home_goals>j.away_goals,0,np.where(j.home_goals==j.away_goals,1,2)); j["y"]=y
j.to_pickle("bf_eval.pkl")
