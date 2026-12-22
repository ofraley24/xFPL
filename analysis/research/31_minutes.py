"""Minutes given a start (8 buckets) and minutes of substitutes: log loss and mean-minutes error by fold."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier as H
from sklearn.linear_model import LogisticRegression as LR
from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler
X13=L.mod("x13","analysis/13_xp_model.py"); ts=sys.argv[1]; d=L.master(ts)
F=X13.MIN_FEATS+X13.START_FEATS; d["bucket"]=np.digitize(d.minutes,X13.EDGES)
s=d[d.started==1]; tr,te=s[s.season<ts],s[s.season==ts]; y=te.bucket.to_numpy(); ag=(int(ts[:4])-1-tr.season.str[:4].astype(int)).to_numpy()
def full(m,X): P=np.zeros((len(X),8)); P[:,m.classes_]=m.predict_proba(X); return P
ll=lambda P:-np.log(np.clip(P[np.arange(len(y)),y],1e-6,1)).mean()
r={}
pm=np.load(L.ROOT/f"data/analysis/cache/pmin_start_{ts}.npy"); 
if pm.shape[1]==len(te): r["live ensemble (order check)"]=ll(pm.mean(0))
live=lambda k,q=None:full(H(max_iter=200,learning_rate=.06,max_depth=5,min_samples_leaf=100,l2_regularization=1.,random_state=k).fit(tr[F].iloc[q] if q is not None else tr[F],tr.bucket.iloc[q] if q is not None else tr.bucket),te[F])
rng=np.random.default_rng(0); r["live style x2"]=ll(sum(live(k,rng.integers(0,len(tr),len(tr))) for k in range(2))/2)
sm=lambda w=None:full(H(max_iter=120,learning_rate=.04,max_leaf_nodes=6,min_samples_leaf=300,l2_regularization=10,random_state=0).fit(tr[F],tr.bucket,sample_weight=w),te[F])
a=sm(); b=sm(.5**(ag/2.)); r["small trees"]=ll(a); r["small trees recency"]=ll(b)
Z=lambda q:np.nan_to_num(q[F].assign(m60=0).to_numpy(float),nan=0.)
c=full(make_pipeline(StandardScaler(),LR(C=.02,max_iter=300,tol=1e-3)).fit(Z(tr),tr.bucket,logisticregression__sample_weight=.5**(ag/2.)),Z(te)); r["logit recency"]=ll(c); r["blend small+logit rec"]=ll(.5*b+.5*c)
base=tr.groupby("position").bucket.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=range(8),fill_value=0); r["position mean"]=ll(base.loc[te.position].to_numpy())
# substitutes: position-only buckets from the live rule vs last two seasons vs small model
q=d[(d.started==0)&(d.minutes>0)]; t2,e2=q[q.season<ts],q[q.season==ts]; y2=e2.bucket.to_numpy(); l2=lambda P:-np.log(np.clip(P[np.arange(len(y2)),y2],1e-6,1)).mean()
era=e2.five_subs.mode().iloc[0]; tt=t2[t2.five_subs==era]; tt=tt if len(tt) else t2
f=lambda z:z.groupby("position").bucket.value_counts(normalize=True).unstack(fill_value=0).reindex(columns=range(8),fill_value=0).loc[e2.position].to_numpy()
r["sub: live rule"]=l2(f(tt)); r["sub: last 2 seasons"]=l2(f(t2[t2.season>=sorted(t2.season.unique())[-2]]))
w2=.5**((int(ts[:4])-1-t2.season.str[:4].astype(int)).to_numpy()/2.)
P=full(H(max_iter=80,learning_rate=.05,max_leaf_nodes=6,min_samples_leaf=300,l2_regularization=10).fit(t2[F],t2.bucket,sample_weight=w2),e2[F]); r["sub: small model"]=l2(P)
bvS={k:s[s.season<ts].minutes[s[s.season<ts].bucket==k].mean() for k in range(1,8)}; bvB={k:t2.minutes[t2.bucket==k].mean() for k in range(1,8)}
r["sub mean min: actual"]=e2.minutes.mean(); r["sub mean min: live (starters' within-bucket)"]=(f(tt)[:,1:]@np.array([bvS[k] for k in range(1,8)])).mean(); r["sub mean min: subs' within-bucket"]=(f(tt)[:,1:]@np.array([bvB[k] for k in range(1,8)])).mean()
r["sub mean min: small model+subs' bucket"]=(P[:,1:]@np.array([bvB[k] for k in range(1,8)])).mean(); r["within bucket1 starters/subs"]=bvS[1]/bvB[1]
pd.Series(r,name=ts).to_json(L.R/f"minutes_{ts}.json")
