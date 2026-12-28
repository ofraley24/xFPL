"""Second-stage model on what the points model leaves behind (y - E), walk-forward from 2022-23: 98_stack.py. Uses lab_*_last:both, own-odds points."""
import lightgbm as lgb
import sys,importlib.util as u; from pathlib import Path; H=Path(__file__).parent; sys.path.insert(0,str(H))
import numpy as np, pandas as pd
R=H.parents[1]/"data/research"; KEY=["season","fixture","element"]; SE=["2021-22","2022-23","2023-24","2024-25"]
f=R/"stack_base.parquet"
if not f.exists():
    import glob; O=[]
    for s in SE:
        w,o=[pd.concat([pd.read_parquet(q) for q in glob.glob(str(R/f"{n}_{s}_*.parquet"))]) for n in ("full_v2","full_v2_odds")]
        x=w.merge(o[KEY+["xp_start","xp_sub","e_minutes_start"]].rename(columns={"xp_start":"os","xp_sub":"ob","e_minutes_start":"oem"}),on=KEY,how="left"); x["os"]=x.os.fillna(x.xp_start); x["ob"]=x.ob.fillna(x.xp_sub)
        l=pd.read_parquet(R/f"lab_{s}_last.parquet")[KEY+["both_s","both_u"]]; c=pd.read_parquet(R/f"fplcache_{s}.parquet",columns=["season","round","element","snap","deadline","penalties_order","corners_and_indirect_freekicks_order","direct_freekicks_order"])
        c=c[c.snap<=c.deadline-pd.Timedelta(hours=1.5)]; c=c[c.snap==c.groupby("round").snap.transform("max")].drop_duplicates(["round","element"]).rename(columns={"penalties_order":"z_pen","corners_and_indirect_freekicks_order":"z_ck","direct_freekicks_order":"z_fk"})
        O.append(x.merge(l,on=KEY).merge(c[["round","element","z_pen","z_ck","z_fk"]],on=["round","element"],how="left"))
    x=pd.concat(O).merge(pd.read_parquet(R/"ff_last.parquet"),on=KEY); e=pd.read_parquet(R/"extra.parquet"); x=x.merge(e[KEY+["own","dval4","odds_f","odds_a","lam_f","lam_a"]+[c for c in e if c.startswith("F90_")]],on=KEY); m=pd.read_parquet(R/"master_prep.parquet"); m=m[m.season.isin(SE)]
    x=x.merge(m[KEY+["code","was_home","value","home","season_progress"]+[c for c in m if c.startswith(("L180_","L540_","L365_"))]],on=KEY); x["E"]=x.both_s*x.os+x.both_u*x.ob; x.to_parquet(f,index=False)
x=pd.read_parquet(f); x=x.copy(); pc=x.position.map({"GKP":0,"DEF":1,"MID":2,"FWD":3}); x["pc"]=pc
for h in ("L180","L540"):
    for c in ("np_shots","npxg","xa","xgchain","np_goals","assists"): x[f"r{h}_{c}"]=x[f"{h}_{c}"]/(x[f"{h}_time"]/90+4)
for c in ("bps","bonus","saves"): x["r_"+c]=x["L365_f_"+c]/(x.L365_f_min/90+4)
for c in ("threat","creativity","influence"): x["r9_"+c]=x["F90_"+c]/(x.F90_min/90+4)
A=["E","both_s","both_u","os","ob","oem","pc"]; C1=["odds_f","odds_a","lam_f","lam_a","home","season_progress"]; CR=["x_own","x_own_rk","x_ownshare","x_net","x_net1","x_buy","x_ep","x_form","value","dval4"]; SP=["z_pen","z_ck","z_fk"]; FM=[c for c in x if c.startswith(("rL","r_b","r_s","r9_"))]+["L180_time"]
V={"calib":A,"+match":A+C1,"+crowd":A+C1+CR,"+setpiece":A+C1+SP,"+form":A+C1+FM,"all":A+C1+CR+SP+FM}
for c in V: x["E "+c]=np.nan
own=x.own>=.004
for t in SE[1:]:
    tr=x[(x.season<t)&own]; te=x.season==t
    for v,F in V.items():
        p=0
        for s in range(4):
            g=lgb.LGBMRegressor(n_estimators=150,learning_rate=.03,num_leaves=6,min_child_samples=400,reg_lambda=20,colsample_bytree=.5,subsample=.6,subsample_freq=1,random_state=s,n_jobs=6,verbose=-1).fit(tr[F].to_numpy("float32"),(tr.total_points-tr.E).to_numpy("float32")); p=p+g.predict(x.loc[te,F].to_numpy("float32"))/4
        x.loc[te,"E "+v]=x.E[te]+p
        if v=="all": print(t,pd.Series(g.feature_importances_,F).sort_values(ascending=False).head(12).to_dict())
z=x[x.season>SE[0]].groupby(["season","round","element"],as_index=False).agg({**{c:"sum" for c in x if c=="E" or c.startswith("E ")},"total_points":"sum","own":"first"}); z=z[z.own>=.01]; rng=np.random.default_rng(0)
d0=(z.E-z.total_points)**2; print("reference RMSE",d0.mean()**.5)
for c in ["E "+v for v in V]:
    d=(z[c]-z.total_points)**2-d0; g=d.groupby([z.season,z["round"]]).agg(["sum","size"]).to_numpy(); i=rng.integers(0,len(g),(1000,len(g))); q=np.percentile(g[i,0].sum(1)/g[i,1].sum(1),[2.5,97.5]); print(f"{c[2:]:10s} MSE {d.mean():+.4f} ({q[0]:+.4f},{q[1]:+.4f}) seasons",d.groupby(z.season).mean().round(3).tolist())
# what does the crowd know that E does not: partial correlation among likely starters
q=x[(x.both_s>.7)&(x.own>=.01)]; r=q.total_points-q.E
for c in CR+SP+C1+["E","os"]: 
    v=q[c]; k=v.notna(); print(c,round(np.corrcoef(v[k].rank(),r[k])[0,1],3),end="  ")
