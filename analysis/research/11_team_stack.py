import sys
import numpy as np, pandas as pd, statsmodels.api as sm
from pathlib import Path
from joblib import Parallel, delayed
sys.path.insert(0, str(Path(__file__).parent))
import lib_team as T
m=T.matches()
xg=lambda a:(a*m.home_xG+(1-a)*m.home_goals,a*m.away_xG+(1-a)*m.away_goals)
mk=(m.close_h.fillna(m.pre_h),m.close_a.fillna(m.pre_a))
spec={"xg400":dict(y=xg(.7),hl=400,tau=.3,bf=.7,k=1),"xg200":dict(y=xg(.7),hl=200,tau=.3,bf=.8,k=1),
 "xg800":dict(y=xg(.7),hl=800,tau=.3,bf=.8,k=1),
 "mk15":dict(y=mk,hl=15,tau=.35,bf=1,k=20),"mk30":dict(y=mk,hl=30,tau=.35,bf=1,k=20),"mk60":dict(y=mk,hl=60,tau=.35,bf=1,k=20),"mk120":dict(y=mk,hl=120,tau=.35,bf=.7,k=20)}
def run(s): return T.fit_predict(m,*s["y"],hl=s["hl"],tau_a=s["tau"],tau_d=s["tau"],break_f=s["bf"],k_obs=s["k"])
P=dict(zip(spec,Parallel(8)(delayed(run)(s) for s in spec.values())))
P["pi"]=m[["pi_h","pi_a"]].to_numpy(); P["odds"]=m[["pre_h","pre_a"]].to_numpy()
np.savez(T.R/"team_preds.npz",**P)
SE=["2018-19","2019-20","2020-21","2021-22","2022-23","2023-24","2024-25"]
def stack(names):
    X=np.concatenate([np.stack([np.log(P[n][:,s]) for n in names],1) for s in (0,1)])
    # defence-side information: opponent's rate as extra regressor is not used
    y=np.r_[m.home_goals,m.away_goals].astype(float); se=np.r_[m.season,m.season]; out=np.full(len(y),np.nan)
    for s in SE:
        tr=(se<s)&(se>="2016-17"); r=sm.GLM(y[tr],sm.add_constant(X[tr]),family=sm.families.Poisson()).fit()
        out[se==s]=r.predict(sm.add_constant(X[se==s]))
    return out.reshape(2,-1).T, r.params
rows=[]
y=m[["home_goals","away_goals"]].to_numpy()
base=None
for names in (["pi"],["odds"],["xg400"],["xg200"],["mk15"],["mk30"],["mk60"],["mk120"],["pi","mk30"],["pi","mk60"],["xg200","mk30"],["xg200","mk60"],["xg400","mk30"],["xg400","mk60"],["pi","xg400","mk60"],["pi","xg800","mk30"],["odds","mk30"],["odds","pi"],["mk15","mk120"]):
    L,b=stack(names); l=pd.Series(T.ll(y,L).mean(1)); g=l.groupby(m.season).mean().reindex(SE)
    rows.append({"m":"+".join(names),"all":g.mean(),**g.round(4).to_dict(),"b":np.round(b,2)})
print(pd.DataFrame(rows).round(5).to_string())
