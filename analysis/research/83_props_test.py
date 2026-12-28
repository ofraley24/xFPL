"""Do goalscorer / assist prices (24 h before the deadline) add to the best model so far? Forward chained: gameweeks in blocks, coefficients from earlier gameweeks only.
83_props_test.py <test season> [earlier seasons used for fitting,...]"""
import sys,glob; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd, statsmodels.api as sm; from scipy.special import gammaln
R=L.R; ts=sys.argv[1]; prev=sys.argv[2].split(",") if len(sys.argv)>2 else []; p=pd.read_parquet(R/"props.parquet").drop(columns="round"); X=[]
for s in prev+[ts]:
    w=pd.concat([pd.read_parquet(q) for q in glob.glob(str(R/f"full_v2_odds_{s}_*.parquet"))])[L.KEY+["round","position","minutes","started","total_points","xp_start","xp_sub"]]
    q=pd.read_parquet(R/f"part_v2_odds_{s}.parquet")[["season","fixture","element","e_goals","e_assists","e_bonus","goals_scored"]]
    m=L.master("2025-26"); m=m[m.season==s][L.KEY+["assists","was_home"]]; a=pd.read_parquet(R/f"tmf_{s}.parquet").drop(columns=["round"]); X.append(w.merge(q,on=L.KEY,how="left").merge(m,on=L.KEY).merge(a,on=L.KEY).merge(p,on=L.KEY,how="left"))
x=pd.concat(X,ignore_index=True); x["blk"]=np.where(x.season==ts,(x["round"]-1)//6+1,0); f=(x.started==1)&(x.position!="GKP")
FP=["DEF","MID","FWD"]; gp=x.position.map({"DEF":6,"MID":5,"FWD":4,"GKP":10}).to_numpy(float)
# bonus gained per expected goal / assist: from the model's own numbers, no results
sl={}
for P in FP: z=x[f&(x.position==P)&x.e_goals.notna()]; sl[P]=sm.OLS(z.e_bonus,sm.add_constant(z[["e_goals","e_assists"]])).fit().params[["e_goals","e_assists"]].tolist()
def fit(tr,te,y,e,lr):
    "rate = exp(a + b log model + c log market): Poisson, starters with a price; fixed shape everywhere else"
    D=lambda z:np.c_[np.ones(len(z)),np.log(z[e].clip(lower=1e-3)),z[lr]]; g=sm.GLM(tr[y],D(tr),family=sm.families.Poisson()).fit_regularized(alpha=0) if 0 else sm.GLM(tr[y],D(tr),family=sm.families.Poisson()).fit(); return np.exp(D(te)@np.asarray(g.params)),g.params
def base(tr,te,y,e): return te[e]*tr[y].sum()/tr[e].sum()
for c in ("g_new","a_new"): x[c]=np.nan
ll=lambda y,m:y*np.log(m)-m-gammaln(y+1); out=[]
for b in sorted(x.blk.unique()):
    if b==0 or (b==1 and not prev): continue
    tr_=x[f&(x.blk<b)]; te_=x[f&(x.blk==b)]
    for k,y,e,lr in (("g","goals_scored","e_goals","lr_g"),("a","assists","e_assists","lr_a")):
        tr,te=tr_[tr_[lr].notna()&tr_[e].notna()],te_[te_[lr].notna()&te_[e].notna()]; mu,co=fit(tr,te,y,e,lr); mo=D0=np.exp(np.log(te[lr]*0+1)); 
        only=sm.GLM(tr[y],np.c_[np.ones(len(tr)),tr[lr]],family=sm.families.Poisson()).fit(); mm=only.predict(np.c_[np.ones(len(te)),te[lr]]); bs=base(tr,te,y,e); yy=te[y].to_numpy(float)
        x.loc[te.index,k+"_new"]=mu; x.loc[te.index,k+"_base"]=te[e]; out.append((k,b,len(te),ll(yy,bs.to_numpy()).sum(),ll(yy,mm).sum(),ll(yy,mu).sum(),*np.round(co,2)))
o=pd.DataFrame(out,columns=["mkt","blk","n","model","market only","both","const","b model","c market"]); o["gain market only"],o["gain both"]=o["market only"]-o.model,o.both-o.model; print(o.drop(columns=["model","market only","both"]).round(2).to_string()); print(o.groupby("mkt")[["n","gain market only","gain both"]].sum().round(1))
t=x[(x.season==ts)&x.has&((x.blk>1)|bool(prev))].copy(); G=gp[t.index]; P=t.position
dg=(t.g_new-t.e_goals).fillna(0); da=(t.a_new-t.e_assists).fillna(0); bg=P.map(lambda q:sl.get(q,[0,0])[0]); ba=P.map(lambda q:sl.get(q,[0,0])[1])
t["xprop"]=t.xp_start+(G+bg)*dg+(3+ba)*da
q=t[(t.started==1)&(t.position!="GKP")]; print("starters: MSE",round(((q.xp_start-q.total_points)**2).mean(),4),"->",round(((q.xprop-q.total_points)**2).mean(),4),"boot",np.round(L.boot(q,"xprop","xp_start"),4))
x.to_parquet(R/f"props_{ts}.parquet",index=False)
