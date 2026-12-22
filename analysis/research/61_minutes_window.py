"""Training window for minutes given a start, and minutes of substitutes (v2 estimators): 61_minutes_window.py <season>"""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd
from sklearn.pipeline import make_pipeline; from sklearn.preprocessing import StandardScaler; from sklearn.linear_model import LogisticRegression as LR
V=L.mod("v2","analysis/48_xp_model_v2.py"); ts=sys.argv[1]; d=L.master(ts); d["bucket"]=np.digitize(d.minutes,V.X13.EDGES); F=V.FEATS
Y=int(ts[:4]); s=d[d.started==1]; q=d[(d.started==0)&(d.minutes>0)]
def W(t):
    ag=Y-1-t.season.str[:4].astype(int).to_numpy(); f=(t.five_subs==1).to_numpy(); h=.5**(ag/2.)
    return {"all seasons equal":np.ones(len(t)),"half-life 2 (v2)":h,"half-life 1":.5**ag,"5-sub only":f*1.,"5-sub only, half-life 2":f*h,"half-life 2, pre-5-sub x0.25":h*np.where(f,1,.25),"last season only":(ag==0)*1.,"last 2 seasons":(ag<=1)*1.}
r={}
for nm,x in (("start",s),("sub",q)):
    tr,te=x[x.season<ts],x[x.season==ts]; y=te.bucket.to_numpy(); mu=tr.minutes.groupby(tr.bucket).mean()
    for k,w in W(tr).items():
        i=np.flatnonzero(w>0); a,b,c=tr.iloc[i][F],tr.bucket.to_numpy()[i],w[i]; P=V._full(V._gb(a,b,c,120 if nm=="start" else 100),te[F])
        if nm=="start": m=make_pipeline(StandardScaler(),LR(C=.02,max_iter=200,tol=1e-2)).fit(np.nan_to_num(a.to_numpy(float)),b,logisticregression__sample_weight=c); P=.5*P+.5*V._full(m,np.nan_to_num(te[F].to_numpy(float)))
        e=P@np.array([mu.get(j,0) for j in range(8)]); r[nm+" | "+k]=[-np.log(np.clip(P[np.arange(len(y)),y],1e-6,1)).mean(),e.mean()-te.minutes.mean(),P[:,7].mean()-(y==7).mean()]
pd.DataFrame(r,index=["ll","min_err","p90_err"]).T.to_json(L.R/f"minwin_{ts}.json")
