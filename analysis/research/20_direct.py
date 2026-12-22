"""Is there signal the structural model leaves behind? Direct boosting on points given a start, and blends."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.ensemble import HistGradientBoostingRegressor as H
from sklearn.linear_model import Ridge
d=L.master(); s=d[d.started==1].copy()
s["own"]=s.selected/s.groupby(["season","round"]).selected.transform("sum")*15   # approx share (starters only)
F=[c for c in s.columns if c.startswith(("L180_","L540_","L365_"))]
for hl in ("L180","L540"):
    for c in ("np_shots","npxg","xa","xgchain","np_goals","assists","pen_att"): s[f"r{hl}_{c}"]=s[f"{hl}_{c}"]/(s[f"{hl}_time"]/90+4)
    s[f"sh{hl}"]=s[f"{hl}_npxg"]/(s[f"{hl}_team_np_on"]+4)
for c in ("bps","bonus","saves","yel"): s[f"r_{c}"]=s[f"L365_f_{c}"]/(s.L365_f_min/90+4)
X=[c for c in s if c.startswith(("rL","shL","r_"))]+["value","own","xg_for_pi","xg_against_pi","home","m5","st_n10","st_full5","st_mean5","L540_time","L365_f_min","pos_GKP","pos_DEF","pos_MID","pos_FWD","price_rank","own_share_team","season_progress","prev_season_mpf","rest_days"]
def fold(ts):
    tr,te=s[s.season<ts],s[s.season==ts]
    P=np.zeros(len(te))
    for k in range(4):
        P+=H(max_iter=250,learning_rate=.03,max_leaf_nodes=8,min_samples_leaf=300,l2_regularization=10,random_state=k,max_bins=128).fit(tr[X].sample(frac=.8,random_state=k),tr.total_points.loc[tr.sample(frac=.8,random_state=k).index]).predict(te[X])/4
    # linear by position
    Z=lambda q: np.nan_to_num(np.concatenate([q[X].to_numpy(float)*(q[f"pos_{p}"].to_numpy()[:,None]) for p in ("GKP","DEF","MID","FWD")],1))
    A,B=Z(tr),Z(te); mu,sd=A.mean(0),A.std(0)+1e-9
    return pd.DataFrame({**{k:te[k] for k in L.KEY},"gbm":P,"lin":Ridge(3000).fit((A-mu)/sd,tr.total_points).predict((B-mu)/sd)})
r=pd.concat(Parallel(6)(delayed(fold)(t) for t in L.DEV))
x=pd.read_parquet(L.S/"xp_pred.parquet",columns=L.KEY+["round","position","xp","total_points","value","selected"]); x=x[x.season<="2024-25"].merge(r,on=L.KEY)
x["b"]=.5*x.xp+.5*x.gbm; x["c"]=.4*x.xp+.3*x.gbm+.3*x.lin
x.to_parquet(L.R/"direct.parquet")
print(pd.DataFrame({c:L.metrics(x,c) for c in ("xp","gbm","lin","b","c")}).T.round(4))
for c in ("gbm","lin","b","c"): print(c,np.round(L.boot(x,c,"xp"),4), [round(np.sqrt(((g[c]-g.total_points)**2).mean())-np.sqrt(((g.xp-g.total_points)**2).mean()),4) for _,g in x.groupby("season")])
