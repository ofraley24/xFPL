"""Per-fold training features exactly as 13_xp_model.fit_season (priors, split-half EB), saved for the component screens."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd, pickle
from joblib import Parallel, delayed
X13=L.mod("x13","analysis/13_xp_model.py")
f=L.R/"split_half.parquet"
if not f.exists():
    H=X13.EB.split_half_table(X13.EB.player_seasons()); H[H.season<=2025].to_parquet(f)   # Understat season = start year
H=pd.read_parquet(f)
def one(ts):
    d=L.master(ts); tr=d[d.season<ts]; pri=X13.priors(tr); km=X13.estimate_k_full(H,int(ts[:4])-1)
    a=d[(d.minutes>0)]
    F=pd.concat([X13.fixed_features(a,pri),X13.eb_features(a,km)[0]],axis=1)
    pd.concat([a,F],axis=1).to_parquet(L.R/f"fold_{ts}.parquet",index=False)
L.master()
Parallel(4)(delayed(one)(t) for t in L.DEV)
