"""Component screen: out-of-sample log-likelihood (nats, starters of each dev season) of candidate specs minus the live spec."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd, statsmodels.api as sm
from joblib import Parallel, delayed
from scipy.special import gammaln
X13=L.mod("x13","analysis/13_xp_model.py"); G=X13.GLM_SPECS
sl=lambda n,d,pr,k: np.log(np.clip((n+pr*k)/(d+k),1e-5,None))
def feats(d,trmask):
    e=d.e; a=d[trmask]
    def rate(n,den,k,scale=1.):
        num=d[n]; dd=d[den]/scale
        pr=(num[trmask].groupby(d.position[trmask]).sum()/dd[trmask].groupby(d.position[trmask]).sum())
        return sl(num,dd,d.position.map(pr).to_numpy(float),k)
    d["own"]=d.own.fillna(0)
    d["log_own"]=np.log(d.own+.002)
    d["log_lf"],d["log_la"]=np.log(d.lam_f),np.log(d.lam_a); d["log_of"],d["log_oa"]=np.log(d.odds_f),np.log(d.odds_a)
    for h in ("F90","F365"):
        d[f"thr_{h}"]=rate(f"{h}_threat",f"{h}_team_threat",60); d[f"cre_{h}"]=rate(f"{h}_creativity",f"{h}_team_creativity",60)
        d[f"g_{h}"]=rate(f"{h}_goals_scored",f"{h}_min",8,90); d[f"a_{h}"]=rate(f"{h}_assists",f"{h}_min",8,90)
        d[f"inf_{h}"]=rate(f"{h}_influence",f"{h}_min",5,90)
    d["npxg90"]=rate("L540_npxg","L540_time",5,90); d["npxg90s"]=rate("L180_npxg","L180_time",5,90); d["xgfr"]=rate("L540_npxg","L540_team_np_on",5)
    d["xgfr1080"]=rate("L1080_npxg","L1080_team_np_on",5); d["xafr1080"]=rate("L1080_xa","L1080_team_np_on",5); d["xafr180"]=rate("L180_xa","L180_team_np_on",4)
    d["chain"]=rate("L540_xgchain","L540_team_np_on",5); d["asf"]=rate("L540_assists","L540_xa",5); d["fin"]=rate("L540_np_goals","L540_npxg",10)
    for r in ("dm","am","fw","def"): d[f"role_{r}"]=((d[f"L540_r_{r}"]).fillna(0)+0)/(d.rn.fillna(0)+3)
    d["log_L540t"]=np.log1p(d.L540_time/90)
    for p in ("DEF","MID","FWD"):
        for c in ("log_fr_shots_540","log_quality_540","log_fr_xa_540","log_price","log_lamf"): d[f"{c}_{p}"]=d[c]*d[f"pos_{p}"]
    d["season_n"]=d.season.str[:4].astype(int)-2016
    # league scoring environment: assists per xA and goals level over the previous 365 days are proxied by last season's ratio
    return d.copy()
def rep(x,**k): return [k.get(c,c) for c in x]
go,as_,co,sv,ye=[G[k]["x"] for k in ("goal_open","assist","conceded","saves","yellow")]
lam=dict(log_lamf="log_lf",log_lama="log_la"); od=dict(log_lamf="log_of",log_lama="log_oa")
C={"goal_open":{"base":go,"own share":rep(go,log_sel="log_own"),"market lam":rep(go,**lam),"odds lam (ceiling)":rep(go,**od),"+threat365":go+["thr_F365"],"+threat90":go+["thr_F90"],
 "+goals365":go+["g_F365"],"+finishing":go+["fin"],"+npxg180":go+["npxg90s"],"+xgfr1080":go+["xgfr1080"],"+chain":go+["chain"],"+role":go+["role_fw","role_am","role_dm","role_def"],"+own_d3":go+["own_d3"],"+dval":go+["dval"],"+dval4":go+["dval4"],"+tb":go+["tb1"],"+exp":go+["log_L540t"],
 "pos slopes":go+["log_fr_shots_540_MID","log_fr_shots_540_FWD","log_quality_540_MID","log_quality_540_FWD"]},
"assist":{"base":as_,"own share":rep(as_,log_sel="log_own"),"market lam":rep(as_,**lam),"odds lam (ceiling)":rep(as_,**od),"+creat365":as_+["cre_F365"],"+creat90":as_+["cre_F90"],"+a365":as_+["a_F365"],"+asf":as_+["asf"],"+xafr180":as_+["xafr180"],"+xafr1080":as_+["xafr1080"],
 "+chain":as_+["chain"],"+role":as_+["role_fw","role_am","role_dm","role_def"],"+own_d3":as_+["own_d3"],"+dval":as_+["dval"],"+threat365":as_+["thr_F365"],"+shots":as_+["log_fr_shots_540"],"pos slopes":as_+["log_fr_xa_540_DEF","log_fr_xa_540_MID","log_fr_xa_540_FWD"]},
"conceded":{"base":co,"market lam":rep(co,**lam),"odds lam (ceiling)":rep(co,**od)},
"saves":{"base":sv,"market lam":rep(sv,**lam),"odds lam (ceiling)":rep(sv,**od)},
"yellow":{"base":ye,"market lam":rep(ye,**lam),"+role":ye+["role_fw","role_am","role_dm","role_def"],"+supremacy":ye+["log_lamf"],"+infl":ye+["inf_F365"]}}
def ll(y,mu,b): return (y>0)*np.log(-np.expm1(-mu))-(y==0)*mu if b else y*np.log(mu)-mu-gammaln(y+1)
def one(ts):
    d=pd.read_parquet(L.R/f"fold_{ts}.parquet").merge(pd.read_parquet(L.R/"extra.parquet"),on=L.KEY,how="left")
    ex=[c for c in d if c.startswith(("L1080","L540_r_"))]+["rn","own_d3","dval","dval4","tb1"]; d[ex]=d[ex].fillna(0)
    trm=(d.season<ts).to_numpy(); d=feats(d,trm); out=[]
    for comp,cands in C.items():
        sp=G[comp]; r=d if sp["rows"]=="app" else d[d.position=="GKP"]
        r=r[r[sp["y"]].notna()]
        if sp.get("exclude_gk"): r=r[r.position!="GKP"]
        tr,te=r[r.season<ts],r[(r.season==ts)&(r.started==1)]; y=te[sp["y"]].to_numpy(float)
        res={}
        def pred(x,trr,w=None):
            s={**sp,"x":x}; X=lambda q:sm.add_constant(q[x].astype(float),has_constant="add").assign(log_minutes=np.log(q.e)).to_numpy()
            fam=sm.families.Binomial(sm.families.links.CLogLog()) if sp.get("binary") else sm.families.Poisson()
            yy=trr[sp["y"]].astype(float); yy=(yy>0).astype(float) if sp.get("binary") else yy
            b=sm.GLM(yy.to_numpy(),X(trr),family=fam,offset=np.log(trr.e.to_numpy()),freq_weights=w).fit().params
            return np.exp(X(te)@b)*te.e.to_numpy()
        for k,x in cands.items(): res[k]=pred(x,tr)
        res["starters only"]=pred(cands["base"],tr[tr.started==1])
        res["recency hl2y"]=pred(cands["base"],tr,.5**((int(ts[:4])-tr.season.str[:4].astype(int)-1).to_numpy()/2))
        for k,mu in res.items():
            out.append((comp,k,ts,ll(y,mu,sp.get("binary")).sum(),y.sum()/mu.sum(),np.corrcoef(pd.Series(mu).rank(),y)[0,1]))
    return out
if __name__=="__main__":
    r=pd.DataFrame(sum(Parallel(6)(delayed(one)(t) for t in L.DEV),[]),columns=["comp","cand","fold","ll","ratio","rk"])
    r.to_parquet(L.R/"screen.parquet")
    pd.set_option("display.width",220)
    for c,g in r.groupby("comp",sort=False):
        p=g.pivot(index="cand",columns="fold",values="ll"); dl=(p-p.loc["base"]).round(1); dl["total"]=dl.sum(axis=1); dl["folds+"]=(dl[L.DEV]>0).sum(axis=1)
        dl["rk"]=g.groupby("cand").rk.mean().round(4); dl["ratio"]=g.groupby("cand").ratio.mean().round(3); dl["ratsd"]=g.groupby("cand").ratio.std().round(3)
        print("\n",c); print(dl.sort_values("total",ascending=False).to_string())
