"""Leakage test by corruption: every outcome from a gameweek deadline on is replaced by noise; the features of that gameweek must not move."""
import sys, re; from pathlib import Path; H0=Path(__file__).parent; sys.path.insert(0,str(H0))
import lib_player as L, lib_team as T, numpy as np, pandas as pd
season,rnd=sys.argv[1],int(sys.argv[2]); rng=np.random.default_rng(1); real=pd.read_parquet; tmp=L.R/f"leak_{season}_{rnd}"; tmp.mkdir(exist_ok=True)
D=real(L.S/"master.parquet",columns=["season","round","deadline"]).drop_duplicates(); dl=D[(D.season==season)&(D["round"]==rnd)].deadline.iloc[0]
OUT=["minutes","started","goals_scored","assists","threat","creativity","influence","expected_goals","expected_assists","total_points","yellow_cards","bps","transfers_balance"]
def corrupt(d):
    k=pd.to_datetime(d.kickoff_time,utc=True).dt.tz_localize(None)>=dl
    for c in OUT:
        if c in d: d[c]=np.where(k,rng.integers(0,2,len(d)) if c=="started" else rng.integers(1,90,len(d)),d[c])
    return d
def run(src,argv,bad,reads):
    s=(H0/src).read_text(); g={"__name__":"x","__file__":str(H0/src)}
    s=s.replace('L.R/"extra.parquet"','Path(r"'+str(tmp)+'")/"'+('b' if bad else 'a')+'_extra.parquet"'); s=s.split("def G(X,seed")[0]
    pd.read_parquet=(lambda p,*a,**k: corrupt(real(p,*a,**k)) if bad and Path(str(p)).name in reads else real(p,*a,**k)); sys.argv=["x"]+argv
    try: exec(compile(s,src,"exec"),g)
    finally: pd.read_parquet=real
    return g
reads=("master_prep.parquet","fpl_pm.parquet"); F=[]; NX=[]
for bad in (False,True):
    e=run("05_extra.py",[],bad,reads)["out"]; a=run("33_avail_tune.py",[season],bad,reads); x=pd.concat([a["d"][L.KEY+["round"]],a["X1"]],axis=1)
    e=e[[c for c in e if not c.startswith(("L1080","L540_r","rn"))]]   # screening-only columns, not used by v2
    NX.append(x[(x.season==season)&(x['round']==rnd+2)].merge(e[e.season==season],on=L.KEY).sort_values(L.KEY).reset_index(drop=True))
    m=x[(x.season==season)&(x["round"]==rnd)].merge(e[e.season==season],on=L.KEY); F.append(m.sort_values(L.KEY).reset_index(drop=True))
A,B=F; C1,C2=NX; moved=sum(not np.allclose(C1[c].astype(float),C2[c].astype(float),equal_nan=True) for c in C1 if c not in L.KEY); bad=[c for c in A if c not in L.KEY and not np.allclose(A[c].astype(float),B[c].astype(float),rtol=1e-9,atol=1e-9,equal_nan=True)]
m=T.matches(); k=(m.t>=dl).to_numpy(); i=((m.season==season)&(m["round"]==rnd)).to_numpy(); yh,ya=m.close_h.fillna(m.pre_h),m.close_a.fillna(m.pre_a)
f=lambda a,b:T.fit_predict(m[m.season<=season].reset_index(drop=True),a[m.season<=season].to_numpy(),b[m.season<=season].to_numpy(),hl=30,tau_a=.35,tau_d=.35,break_f=1,k_obs=20)
n=(m.season<=season).sum(); r0,r1=f(yh,ya),f(yh.where(~k,5.),ya.where(~k,.1)); late=np.nanmax(np.abs(r0-r1)); team=np.abs(r0[i[:n]]-r1[i[:n]]).max()
print(f"{season} GW{rnd}: {len(A)} rows, {A.shape[1]-4} features; changed by corruption: {bad or 'none'}; features that DO change two gameweeks later: {moved}; team rates max change {team:.1e} (later gameweeks change by up to {late:.2f}, so the corruption is real)")
import shutil; shutil.rmtree(tmp)
