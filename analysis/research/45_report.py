"""Compare the live model with v2 on a set of seasons: given a start, availability, full expectation. 45_report.py <season> [...]"""
import sys, glob, json, importlib.util as u; from pathlib import Path; H0=Path(__file__).parent; sys.path.insert(0,str(H0))
import lib_player as L, lib_team as T, numpy as np, pandas as pd
s=u.spec_from_file_location("f43",H0/"43_full.py"); F=u.module_from_spec(s); s.loader.exec_module(F)
SE=sys.argv[1:]; res={}
def show(tag,x,a,b):
    m={k:{q:round(v,4) for q,v in L.metrics(x,k).items()} for k in (a,b)}; d=L.boot(x,b,a)
    sea=x.groupby("season").apply(lambda g:((g[b]-g.total_points)**2).mean()-((g[a]-g.total_points)**2).mean())
    print(f"\n{tag} ({len(x):,} rows)"); print(pd.DataFrame(m).T.to_string()); print(f"MSE v2 - live {d[0]:+.4f} (95% CI {d[1]:+.4f} to {d[2]:+.4f}); better in {(sea<0).sum()} of {len(sea)} seasons")
    res[tag]={"live":m[a],"v2":m[b],"dmse":[round(float(v),4) for v in d],"seasons":sea.round(4).to_dict()}
b=pd.read_parquet(L.S/"xp_pred.parquet",columns=L.KEY+["round","position","xp","total_points"]).rename(columns={"xp":"live"}); b=b[b.season.isin(SE)]
r=pd.concat([pd.read_parquet(L.R/f"part_v2_{t}.parquet") for t in SE])
x=b.merge(r[L.KEY+["xp","cdf_lo","cdf_hi","e_goals","e_assists","e_cs","e_bonus","e_dc","goals_scored","assists","clean_sheets","bonus","e_minutes","minutes"]],on=L.KEY,validate="1:1"); show("given a start",x,"live","xp")
for p,g in x.groupby("position"): d=L.boot(g,"xp","live"); print(f"  {p} dMSE {d[0]:+.3f} ({d[1]:+.3f},{d[2]:+.3f}) actual/xP {g.total_points.sum()/g.xp.sum():.3f} (live {g.total_points.sum()/g.live.sum():.3f})")
print("  actual/predicted:",{k:round(x[o].sum()/x[e].sum(),3) for k,o,e in (("goals","goals_scored","e_goals"),("assists","assists","e_assists"),("cs","clean_sheets","e_cs"),("bonus","bonus","e_bonus"),("minutes","minutes","e_minutes"))})
v=np.random.default_rng(0).random(len(x)); pit=x.cdf_lo+v*(x.cdf_hi-x.cdf_lo); print("  PIT 50/80:",round(((pit>.25)&(pit<.75)).mean(),3),round(((pit>.1)&(pit<.9)).mean(),3))
z=F.table(SE); y=z.cls.to_numpy(); ll=lambda c:-np.log(np.clip(z[c].to_numpy(float)[np.arange(len(z)),y],1e-6,1))
a,n=ll(["live_n","live_s","live_u"]),ll(["new_n","new_s","new_u"]); g=(pd.Series(n-a)).groupby([z.season,z["round"]]).agg(["sum","size"]).to_numpy(); i=np.random.default_rng(0).integers(0,len(g),(1000,len(g))); q=np.percentile(g[i,0].sum(1)/g[i,1].sum(1),[2.5,97.5])
print(f"\navailability log loss (balanced): live {a.mean():.4f}, v2 {n.mean():.4f}, diff {(n-a).mean():+.4f} (95% CI {q[0]:+.4f} to {q[1]:+.4f})"); res["availability"]={"live":a.mean(),"v2":n.mean(),"ci":q.tolist()}
w=pd.concat([pd.read_parquet(f) for t in SE for f in glob.glob(str(L.R/f"full_v2_{t}_*.parquet"))]); z=z.merge(w[L.KEY+["xp_start","xp_sub","e_minutes_sub"]].rename(columns={"xp_start":"v2_start","xp_sub":"v2_sub"}),on=L.KEY,how="left"); print("rows without a v2 full prediction but with a live one:",int((z.v2_start.isna()&(z.xp_start>0)).sum()))
su=z[(z.cls==2)&z.e_minutes_sub.notna()]; print(f"substitutes: minutes predicted {su.e_minutes_sub.mean():.1f}, actual {su.minutes.mean():.1f}; points v2 {su.v2_sub.mean():.3f}, live {su.xp_sub.mean():.3f}, actual {su.total_points.mean():.3f}; RMSE v2 {np.sqrt(((su.v2_sub-su.total_points)**2).mean()):.4f}, live {np.sqrt(((su.xp_sub-su.total_points)**2).mean()):.4f}")
z["xp_v2"]=z.new_s*z.v2_start.fillna(0)+z.new_u*z.v2_sub.fillna(0); z=z.merge(pd.read_parquet(L.R/"extra.parquet",columns=L.KEY+["own"]),on=L.KEY,how="left")
show("full expectation, all players",z,"xpb_live","xp_v2"); show("full expectation, owned >= 1%",z[z.own>=.01],"xpb_live","xp_v2"); show("owned >= 1%, new availability only",z[z.own>=.01],"xpb_live","xpb_new")
json.dump(res,open(L.R/f"report_{SE[0]}_{SE[-1]}.json","w"),indent=1,default=float)
