"""Availability screen: three-class log loss (none/start/sub), dev seasons, no team balance."""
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
def lin(X,extra,C=1.,w=None):
    from sklearn.pipeline import Pipeline; from sklearn.compose import ColumnTransformer; from sklearn.preprocessing import SplineTransformer,StandardScaler
    spl=A.SPLINE+extra; pre=ColumnTransformer([("s",Pipeline([("s",SplineTransformer(n_knots=4)),("z",StandardScaler())]),spl),("l",StandardScaler(),[c for c in X if c not in spl])])
    m=Pipeline([("p",pre),("lr",LR(C=C,max_iter=400,tol=1e-3))]); m.fit(X[tr],y[tr],lr__sample_weight=w); return m.predict_proba(X[te])
def gb(X,seed,w=None):
    return H(max_iter=220,learning_rate=.05,max_leaf_nodes=16,min_samples_leaf=200,l2_regularization=5,random_state=seed,max_bins=128).fit(X[tr],y[tr],sample_weight=w).predict_proba(X[te])
rw=.5**(age/3.)
P={}
P["live logit"]=lin(X0,[]); P["logit new"]=lin(X1,["n_es3","n_es8","n_rk_es3"]); P["logit new recency"]=lin(X1,["n_es3","n_es8","n_rk_es3"],w=rw)
P["gb old"]=gb(X0,1); P["gb new"]=gb(X1,1); P["gb new recency"]=gb(X1,1,rw)
P["blend new"]=.5*P["logit new"]+.5*P["gb new"]; P["blend new rec"]=.5*P["logit new recency"]+.5*P["gb new recency"]; P["blend old"]=.5*P["live logit"]+.5*P["gb old"]
out=d.loc[te,L.KEY].copy()
for k in ("live logit","blend new","blend new rec"):
    for j,q in enumerate(("none","start","sub")): out[f"{k}|{q}"]=P[k][:,j]
out.to_parquet(L.R/f"avail_{ts}.parquet")
pd.Series({k:ll(v) for k,v in P.items()},name=ts).to_json(L.R/f"avail_{ts}.json"); print(ts,"done")
