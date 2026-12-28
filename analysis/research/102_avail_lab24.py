# 99 with flags, transfers and ownership 24 h before the deadline (line-up-only network). Run from the xFPL folder.
"""Second round on availability (late flags): 99_avail_lab2.py <season> <variant,...>. Goalkeepers balanced to 1 start, outfield to 10, in every variant."""
import lightgbm as lgb
import sys,time,importlib.util as u; from pathlib import Path; H=Path("analysis/research").resolve(); import numpy as np, pandas as pd
s_=u.spec_from_file_location("lab",H/"94_avail_lab.py"); A=u.module_from_spec(s_); s_.loader.exec_module(A); R=A.R; KEY=A.KEY
def solve(ps,pb,m,g,ns):
    """starts: 1 goalkeeper, 10 outfield per team; substitutes to ns in total."""
    c=np.zeros((g.max()+1,2)); b=np.zeros(g.max()+1); pn=np.maximum(1-ps-pb,1e-9); h=g*2+m; T=np.where(np.arange(2*(g.max()+1))%2==1,1.,10.); c=c.ravel(); G=len(b)
    for _ in range(80):
        es,eb=ps*np.exp(c[h]),pb*np.exp(b[g]); z=pn+es+eb; s,u_=es/z,eb/z; c+=np.clip((T-np.bincount(h,s,2*G))/np.maximum(np.bincount(h,s*(1-s),2*G),.05),-1,1)*.8; b+=np.clip((ns-np.bincount(g,u_,G))/np.maximum(np.bincount(g,u_*(1-u_),G),.3),-1,1)*.8
    return np.c_[1-s-u_,s,u_]
def finish(q,P,ns):
    k=(q.c_k.fillna(1).to_numpy()>0).astype(float); return solve(P[:,1]*k,P[:,2]*k,(q.position=="GKP").to_numpy().astype(int),pd.factorize(q.fixture.astype(str)+q.was_home.astype(str))[0],ns)
def data(net=False):
    d=A.load("24"); e=pd.read_parquet(R/"ff_last.parquet",columns=KEY+["c_k","x_net","x_own"]).rename(columns={"c_k":"e_k24","x_net":"e_net24","x_own":"e_own24"}); d=d.merge(e,on=KEY); d["e_dk"]=d.c_k-d.e_k24
    # flags cleared or raised among team-mates in the same position in the last day
    pos=d.fp.fillna(d.position); g=[d.season,d.fixture,d.was_home,pos]; w=(d.t_st5.fillna(0)*d.e_dk.fillna(0)); d["e_dteam"]=w.groupby(g).transform("sum")-w
    if net:
        fx=pd.read_parquet(R/"tm_fixture_xw.parquet",columns=["season","fixture","game_id"]); xw=pd.read_parquet(R/"tm_player_xw.parquet",columns=["code","player_id"]).drop_duplicates("player_id"); k=d.c_k.fillna(1.); gg=[d.season,d.fixture,d.was_home]
        for p,pat in (("qa","sqn_20*.parquet"),("qb","sqnB_20*.parquet")):   # a: line-ups only, b: also told who is out
            N=pd.concat([pd.read_parquet(f) for f in sorted(R.glob(pat))]).merge(fx,on="game_id").merge(xw,on="player_id").drop_duplicates(["season","fixture","code"]).rename(columns={"q_s":p+"_s","q_u":p+"_u"}); d=d.merge(N[["season","fixture","code",p+"_s",p+"_u"]],on=["season","fixture","code"],how="left",validate="1:1")
            v=d[p+"_s"].fillna(0)*(1-k); d[p+"_vac"]=v.groupby(gg+[pos]).transform("sum")-v; d[p+"_rk"]=(d[p+"_s"]*k).groupby(gg+[d.position]).rank(ascending=False)
    return d
EX=["e_k24","e_net24","e_own24","e_dk","e_dteam"]
if __name__=="__main__":
    ts=sys.argv[1]; VS=sys.argv[2].split(","); d=data(any("net" in v for v in VS)); tr,q=d[d.season<ts],d[d.season==ts].reset_index(drop=True); ns=A.nsub(d,ts); o=q[KEY].copy(); B=A.cols(d,"both"); QA,QB=[[c for c in d if c.startswith(p)] for p in ("qa_","qb_")]
    for v in VS:
        t=time.time(); C=B+(EX if "day" in v else [])+(QA if "netA" in v else [])+(QB if "B" in v and "net" in v else []); w=None; T=tr
        if "rec" in v: w=.5**((int(ts[:4])-1-T.season.str[:4].astype(int))/3.).to_numpy()
        if "flagonly" in v: T=tr[tr.season>="2020-21"]
        if "own" in v: w=np.where(T.own>=.01,2.,1.)
        P=A.fit(T[C],T.y,q[C],w=w)
        if "cat" in v:
            from catboost import CatBoostClassifier as CB
            P=.5*P+.5*CB(iterations=500,learning_rate=.08,depth=6,l2_leaf_reg=10,loss_function="MultiClass",thread_count=4,verbose=0,random_seed=1).fit(T[C].to_numpy("float32"),T.y.to_numpy()).predict_proba(q[C].to_numpy("float32"))
        P=finish(q,P,ns)
        if ts<"2025-26": print(ts,v,len(C),A.score(q,P),round(time.time()-t),"s",flush=True)
        for j,z in enumerate("nsu"): o[f"{v}_{z}"]=P[:,j]
    f=R/f"lab24_{ts}.parquet"
    if f.exists(): p=pd.read_parquet(f); o=p[[c for c in p if c in KEY or c not in o]].merge(o,on=KEY)
    o.to_parquet(f,index=False)
