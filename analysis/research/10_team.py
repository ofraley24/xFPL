import sys, itertools, json
import numpy as np, pandas as pd
from pathlib import Path
from joblib import Parallel, delayed
sys.path.insert(0, str(Path(__file__).parent))
import lib_team as T
m = T.matches()
print(m[["pre_h","close_h","pi_h","deadline"]].notna().groupby(m.season).mean())
TUNE=["2016-17","2017-18","2018-19","2019-20","2020-21","2021-22"]; VAL=["2022-23","2023-24","2024-25"]
if __name__=="__main__":
    for n,a in (("pi",m[["pi_h","pi_a"]]),("odds pre",m[["pre_h","pre_a"]])):
        a=a.to_numpy(); print(n, round(T.score(m,a,TUNE),5), round(T.score(m,a,VAL),5))
    jobs=[]
    for al,hl,tau,bf in itertools.product([.5,.7,.85,1.],[180,270,400,600],[.2,.3],[1.,.7]):
        jobs.append(("xg",al,hl,tau,bf,1.))
    for hl,tau,bf,k in itertools.product([30,60,120,240],[.2,.35],[1.,.7],[1.,5.]):
        jobs.append(("mkt",0,hl,tau,bf,k))
    # npxG has no penalties: rescale to goal level over all earlier seasons is absorbed by the intercept; use xG for alpha blend
    def run(j):
        kind,al,hl,tau,bf,k=j
        if kind=="xg":
            yh,ya=al*m.home_xG+(1-al)*m.home_goals, al*m.away_xG+(1-al)*m.away_goals
        else:
            yh,ya=m.close_h.fillna(m.pre_h),m.close_a.fillna(m.pre_a)
        L=T.fit_predict(m,yh,ya,hl=hl,tau_a=tau,tau_d=tau,break_f=bf,k_obs=k)
        return (*j,T.score(m,L,TUNE),T.score(m,L,VAL))
    r=pd.DataFrame(Parallel(15)(delayed(run)(j) for j in jobs),columns=["kind","al","hl","tau","bf","k","tune","val"])
    for k,g in r.groupby("kind"): print(g.sort_values("tune",ascending=False).head(12).round(5).to_string())
