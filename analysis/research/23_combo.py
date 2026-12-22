"""Combinations of the screen's winners, plus 'substitute' terms as the alternative to dropping substitutes from training."""
import sys, importlib.util; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
sp=importlib.util.spec_from_file_location("s22",Path(__file__).parent/"22_screen.py"); S=importlib.util.module_from_spec(sp); sp.loader.exec_module(S)
import numpy as np, pandas as pd, statsmodels.api as sm; from joblib import Parallel, delayed
L=S.L; rep,go,as_,co,sv,ye,lam=S.rep,S.go,S.as_,S.co,S.sv,S.ye,S.lam
D=["thr_F365","cre_F365"]; roles=["role_fw","role_am","role_dm","role_def"]
subs=["sub","sub_lm"]
g2=rep(go,**lam,log_sel="log_own"); a2=rep(as_,**lam,log_sel="log_own")
C={"goal_open":{"base*":go,"sub terms*":go+subs,"st":go,"st+lam":g2,"st+lam+thr365":g2+["thr_F365"],"st+lam+thr90":g2+["thr_F90"],"st+lam+thr both":g2+["thr_F365","thr_F90"],"st+lam+thr both+xg1080":g2+["thr_F365","thr_F90","xgfr1080"],"sub+lam+thr both*":g2+subs+["thr_F365","thr_F90"],
  "st+lam+thr both+fin":g2+["thr_F365","thr_F90","fin"],"st+lam+thr both+g":g2+["thr_F365","thr_F90","g_F365"]},
 "assist":{"base*":as_,"sub terms*":as_+subs,"st":as_,"st+lam":a2,"st+lam+cre365":a2+["cre_F365"],"st+lam+cre+thr":a2+["cre_F365","thr_F365"],"st+lam+cre+thr both":a2+["cre_F365","thr_F365","cre_F90","thr_F90"],"st+lam+cre90+thr90":a2+["cre_F90","thr_F90"],"st+lam+cre+thr+role":a2+["cre_F365","thr_F365"]+roles,"sub+lam+cre+thr*":a2+subs+["cre_F365","thr_F365"]},
 "conceded":{"base*":co,"sub terms*":co+subs,"st+lam":rep(co,**lam),"sub+lam*":rep(co,**lam)+subs},
 "saves":{"base*":sv,"lam*":rep(sv,**lam),"lam+inf*":rep(sv,**lam)+["inf_F365"]},
 "yellow":{"base*":ye,"role*":ye+roles,"st role":ye+roles,"sub terms*":ye+subs,"role+sub*":ye+roles+subs,"role+sub+creat*":ye+roles+subs+["cre_F365","thr_F365"],"role+sub+n*":ye+roles+subs+["season_n"]}}
def one(ts):
    d=pd.read_parquet(L.R/f"fold_{ts}.parquet").merge(pd.read_parquet(L.R/"extra.parquet"),on=L.KEY,how="left")
    ex=[c for c in d if c.startswith(("L1080","L540_r_"))]+["rn","own_d3","dval","dval4","tb1"]; d[ex]=d[ex].fillna(0)
    d=S.feats(d,(d.season<ts).to_numpy()); d["sub"]=1.-d.started; d["sub_lm"]=d["sub"]*np.log(d.e); out=[]
    for comp,cs in C.items():
        q=S.G[comp]; r=d if q["rows"]=="app" else d[d.position=="GKP"]; r=r[r[q["y"]].notna()]
        if q.get("exclude_gk"): r=r[r.position!="GKP"]
        for k,x in cs.items():
            tr=r[r.season<ts]; tr=tr if k.endswith("*") else tr[tr.started==1]
            X=lambda z:sm.add_constant(z[x].astype(float),has_constant="add").assign(log_minutes=np.log(z.e)).to_numpy()
            b_=q.get("binary"); fam=sm.families.Binomial(sm.families.links.CLogLog()) if b_ else sm.families.Poisson(); y=tr[q["y"]].astype(float)
            fit=sm.GLM(((y>0).astype(float) if b_ else y).to_numpy(),X(tr),family=fam,offset=np.log(tr.e.to_numpy())).fit()
            for grp in (1,0):
                te=r[(r.season==ts)&(r.started==grp)]
                if comp=="saves" and not grp: continue
                mu=np.exp(X(te)@fit.params)*te.e.to_numpy(); yt=te[q["y"]].to_numpy(float)
                dec=mu>=np.quantile(mu,.9)
                out.append((comp,k,ts,grp,S.ll(yt,mu,b_).sum(),yt.sum()/mu.sum(),yt[dec].sum()/mu[dec].sum(),np.round(dict(zip(["c"]+x+["lm"],fit.params)).get("thr_F365",0),2)))
    return out
r=pd.DataFrame(sum(Parallel(6)(delayed(one)(t) for t in L.DEV),[]),columns=["comp","cand","fold","st","ll","ratio","top","b"])
pd.set_option("display.width",220)
for c,g in r.groupby("comp",sort=False):
    p=g[g.st==1].pivot(index="cand",columns="fold",values="ll"); dl=(p-p.loc["base*"]).round(1); dl["total"]=dl.sum(axis=1)
    q=g[g.st==0].groupby("cand").ll.sum()
    if len(q): dl["subs"]=(q-q["base*"]).round(1)
    a=g[g.st==1].groupby("cand"); dl["ratio"]=a.ratio.mean().round(3); dl["top"]=a.top.mean().round(3); dl["b_thr"]=a.b.mean()
    print("\n",c); print(dl.sort_values("total",ascending=False).to_string())
