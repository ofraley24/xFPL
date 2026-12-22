"""Walk-forward post-processing of v2's xP: position calibration, shrinkage, and a blend with the direct boosting / ridge models."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd
x=pd.read_parquet(L.R/"run_v2.parquet").merge(pd.read_parquet(L.R/"direct.parquet")[L.KEY+["gbm","lin"]],on=L.KEY)
y=x.total_points.to_numpy(float); out={}
def wf(X,pen,name):
    o=np.full(len(x),np.nan)
    for s in L.DEV[1:]:
        t=(x.season<s).to_numpy(); e=(x.season==s).to_numpy(); r=y-x.xp.to_numpy()   # ridge on the residual: shrinks to "no change"
        b=np.linalg.solve(X[t].T@X[t]+np.diag(pen),X[t].T@r[t]); o[e]=x.xp.to_numpy()[e]+X[e]@b
    x[name]=o
D=np.stack([(x.position==p).to_numpy(float) for p in("GKP","DEF","MID","FWD")],1); c=(x.xp-x.xp.mean()).to_numpy()[:,None]
wf(D,[300]*4,"pos offset"); wf(np.c_[D,D*c],[300]*8,"pos linear"); wf(np.c_[np.ones(len(x)),c],[300]*2,"linear")
wf(np.c_[(x.gbm-x.xp),(x["lin"]-x.xp)],[300]*2,"blend gbm+lin"); x["blend .8/.1/.1"]=.8*x.xp+.1*x.gbm+.1*x["lin"]; x["blend .6/.2/.2"]=.6*x.xp+.2*x.gbm+.2*x["lin"]
z=x[x.season>"2019-20"]
for k in ("xp","pos offset","pos linear","linear","blend gbm+lin","blend .8/.1/.1","blend .6/.2/.2"):
    b=L.boot(z,k,"xp"); print(f"{k:16s}",{a:round(v,4) for a,v in L.metrics(z,k).items()},np.round(b,4),int((z.groupby("season").apply(lambda g:((g[k]-g.total_points)**2).mean()-((g.xp-g.total_points)**2).mean())<0).sum()))
print("component ratios actual/pred by season"); g=x.groupby("season")
print(pd.DataFrame({"pts":g.total_points.sum()/g.xp.sum(),"goals":g.goals_scored.sum()/g.e_goals.sum(),"assists":g.assists.sum()/g.e_assists.sum(),"cs":g.clean_sheets.sum()/g.e_cs.sum(),"bonus":g.bonus.sum()/g.e_bonus.sum(),"min":g.minutes.sum()/g.e_minutes.sum()}).round(3))
g=x.groupby("position"); print(pd.DataFrame({"pts":g.total_points.sum()/g.xp.sum(),"goals":g.goals_scored.sum()/g.e_goals.sum(),"assists":g.assists.sum()/g.e_assists.sum(),"cs":g.clean_sheets.sum()/g.e_cs.sum(),"bonus":g.bonus.sum()/g.e_bonus.sum()}).round(3))
x["rk"]=x.groupby(["season","round"]).xp.rank(ascending=False)
for k in (5,10,20): t=x[x.rk<=k]; print("top",k,round(t.total_points.sum()/t.xp.sum(),3))
u=np.random.default_rng(0).random(len(x)); pit=x.cdf_lo+u*(x.cdf_hi-x.cdf_lo); print("PIT 50/80:",((pit>.25)&(pit<.75)).mean().round(3),((pit>.1)&(pit<.9)).mean().round(3))
