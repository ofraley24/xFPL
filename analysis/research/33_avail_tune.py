"""Availability tuning: three-class log loss (none/start/sub), dev seasons, no team balance."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.linear_model import LogisticRegression as LR
A=L.mod("a30","analysis/30_availability.py")
ts=sys.argv[1]; d=L.master(ts).merge(pd.read_parquet(L.R/"extra.parquet",columns=L.KEY+["own","own_d3","dval","dval4","tb1"]),on=L.KEY,how="left").fillna({"own":0})
d=d.sort_values(["code","kickoff_time","fixture"]).reset_index(drop=True)
# exponentially weighted start / appearance history as of the deadline (double gameweek: first fixture's value)
c,st,mi=d.code.to_numpy(),d.started.to_numpy(float),(d.minutes>0).to_numpy(float); same=((d.season==d.season.shift())&(d["round"]==d["round"].shift())&(d.code==d.code.shift())).to_numpy()
sn=d.season.to_numpy()
for nm,h in (("1",1.),("3",3.),("8",8.),("20",20.)):
    for lab,v in (("es",st),("ea",mi)):
        o=np.zeros(len(d)); x=n=0.; w=.5**(1/h)
        for i in range(len(d)):
            if i==0 or c[i]!=c[i-1]: x=n=0.
            o[i]=o[i-1] if same[i] else (x+.0)/(n+.3)
            x=x*w+v[i]; n=n*w+1
        d[lab+nm]=o
# same-season-only starts share, and the run of current-season fixtures
g=d.groupby(["code","season"]); d["cs_n"]=g.cumcount(); d["cs_st"]=(g.started.cumsum()-d.started)/(d.cs_n+1)
d.loc[same,["cs_n","cs_st"]]=np.nan; d[["cs_n","cs_st"]]=d[["cs_n","cs_st"]].ffill()
gp=[d.season,d.fixture,d.was_home,d.position]
for k in ("es3","es8"):
    d["rk_"+k]=d[k].groupby(gp).rank(ascending=False,method="average"); d["sum_"+k]=d[k].groupby(gp).transform("sum")
NEW=["es1","es3","es8","es20","ea1","ea3","ea8","cs_n","cs_st","rk_es3","rk_es8","sum_es3","sum_es8","own_d3","dval","dval4","tb1"]
X0=pd.concat([A.design(d)[A.design_columns()]],axis=1); X1=pd.concat([X0,d[NEW].fillna(0).add_prefix("n_"),d[["position"]].assign(b=d.own,r=d.opp_rest_days.fillna(7).clip(upper=20),ng=d.next_gap_days.fillna(7).clip(upper=20)).drop(columns="position")],axis=1)
y=A.classes(d); tr,te=(d.season<ts).to_numpy(),(d.season==ts).to_numpy(); sea=d.season[tr].str[:4].astype(int).to_numpy(); age=int(ts[:4])-1-sea
ll=lambda P:-np.log(np.clip(P[np.arange(te.sum()),y[te]],1e-6,1)).mean()
def G(X,seed,it,lr,lv,ms,l2): return H(max_iter=it,learning_rate=lr,max_leaf_nodes=lv,min_samples_leaf=ms,l2_regularization=l2,random_state=seed,max_bins=128).fit(X[tr],y[tr]).predict_proba(X[te])
X2=pd.concat([X1,d[["xg_for_pi","xg_against_pi","L180_log","L540_log","us_days_log"]].astype(float)],axis=1)
p1=G(X1,1,220,.05,16,200,5); p2=G(X2,1,220,.05,16,200,5); p3=G(X2,2,350,.035,10,300,10); p4=G(X2,3,250,.05,8,400,20); av=(p2+p3+p4)/3
q=d.loc[te,L.KEY].reset_index(drop=True); q[["none","start","sub"]]=av; q.to_parquet(L.R/f"avail2_{ts}.parquet")
pd.Series({"gb new":ll(p1),"+ratings/understat":ll(p2),"small slow":ll(p3),"8 leaves":ll(p4),"avg of last 3":ll(av)}).to_json(L.R/f"availtune_{ts}.json")
