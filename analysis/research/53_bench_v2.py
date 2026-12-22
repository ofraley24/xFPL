"""v2 against the live model under FPL Bench's rules (42_bench_flags.py scorer), 2021-22..2025-26, live injury flags applied to both. 2026-27 excluded.
53_bench_v2.py <season> writes bench_v2_<season>.parquet; 53_bench_v2.py report prints the summary."""
import sys, importlib.util as u; from pathlib import Path; H0=Path(__file__).parent; sys.path.insert(0,str(H0))
import lib_player as L, numpy as np, pandas as pd, glob
R=L.R; ROOT=H0.parent.parent; SE=["2021-22","2022-23","2023-24","2024-25","2025-26"]
def mod(n,p): s=u.spec_from_file_location(n,p); m=u.module_from_spec(s); s.loader.exec_module(m); return m
if sys.argv[1]=="report":
    x=pd.concat([pd.read_parquet(R/f"bench_v2_{s}.parquet") for s in SE]); K=["rmse","mae","ndcg","top15","pts"]
    t=x.groupby("season")[[f"{k}_{m}" for k in K for m in ("live","v2")]].mean(); t.loc["all"]=x[t.columns].mean(); print(t.round(3).T.to_string()); print(x.groupby("season").size().to_dict())
    r=np.random.default_rng(0); i=r.integers(0,len(x),(4000,len(x)))
    for k in K:
        d=(x[f"{k}_v2"]-x[f"{k}_live"]).to_numpy(); q=np.percentile(d[i].mean(1),[2.5,97.5]); print(f"{k:6s} v2-live {d.mean():+.4f} (95% CI {q[0]:+.4f} to {q[1]:+.4f}) weeks v2 better {((d<0) if k in ('rmse','mae') else (d>0)).sum()}/{len(d)}")
    sys.exit()
s=sys.argv[1]; assert s in SE
B=mod("b42",ROOT/"analysis/42_bench_flags.py"); F=mod("f43",H0/"43_full.py")
f=pd.read_parquet(ROOT/"data/analysis/availability_flags_predictions.parquet",filters=[("season","==",s),("target_h","==",24)])
k=np.where(f.p_start>1e-9,f.A_start/f.p_start.clip(1e-12),f.A_sub/f.p_sub.clip(1e-12)); f=f.assign(k=np.clip(k,0,1))
v=pd.read_parquet(R/f"avail2_{s}.parquet"); a=pd.read_parquet(L.S/"full_xp.parquet",columns=L.KEY+["xp_start","xp_sub"])
w=pd.concat([pd.read_parquet(q) for q in glob.glob(str(R/f"full_v2_{s}_*.parquet"))])[L.KEY+["xp_start","xp_sub"]].rename(columns={"xp_start":"v_st","xp_sub":"v_su"})
n0=len(f); f=f.merge(v,on=L.KEY,how="left",validate="1:1").merge(a[a.season==s],on=L.KEY,how="left",validate="1:1").merge(w,on=L.KEY,how="left",validate="1:1"); assert len(f)==n0 and f.start.notna().all()
c=["xp_start","xp_sub","v_st","v_su"]; f[c]=f[c].fillna(0)
g=pd.factorize(f.fixture.astype(str)+f.was_home.astype(str))[0]; n=F.nsub(s)
def bal(ps,pb): ps,pb=ps*f.k,pb*f.k; p=F.balance(ps.to_numpy(float),pb.to_numpy(float),(1-ps-pb).to_numpy(float),g,n); return p[0],p[1]
ls,lb=bal(f.p_start,f.p_sub); ns,nb=bal(f.start,f["sub"]); print(s,"balance check vs live code: mean |dP(start)|",np.abs(ls-f.Ab_start).mean().round(4))
f["live"]=ls*f.xp_start+lb*f.xp_sub; f["v2"]=ns*f.v_st+nb*f.v_su
pm=pd.read_csv(ROOT/"data/fpl/fpl_player_match.csv",usecols=["season","element","fixture","total_points","minutes","team_id"]); pm=pm[pm.season==s].drop_duplicates(["element","fixture"])
h=pd.read_parquet(ROOT/"data/interim/hist_flags_transfers.parquet",columns=["season","round","target_h","element","best","now_cost","selected_by_percent"]); h=h[h.best&(h.target_h==24)&(h.season==s)]
G=f[["round","element","fixture","position","live","v2"]].merge(pm,on=["element","fixture"],how="left").groupby(["round","element"],as_index=False).agg({"live":"sum","v2":"sum","total_points":"sum","minutes":"sum","position":"first","team_id":"first"}).merge(h[["round","element","now_cost","selected_by_percent"]],on=["round","element"])
top=lambda p,y:len(set(np.argsort(-p,kind="stable")[:15])&set(np.argsort(-y,kind="stable")[:15]))/15
def nd(p,y): y=np.maximum(y,0); D=1/np.log2(np.arange(2,17)); return (y[np.argsort(-p,kind="stable")[:15]]*D).sum()/(np.sort(y)[::-1][:15]*D).sum()
out=[]
for r,x in G.groupby("round"):
    o=x[x.selected_by_percent>=1]; z=x[x.now_cost.notna()&x.team_id.notna()].reset_index(drop=True); q={"season":s,"round":r}
    for m in ("live","v2"):
        e=o[m]-o.total_points; p,y=x[m].to_numpy(float),x.total_points.to_numpy(float)
        q|={f"rmse_{m}":np.sqrt((e**2).mean()),f"mae_{m}":e.abs().mean(),f"ndcg_{m}":nd(p,y),f"top15_{m}":top(p,y),f"pts_{m}":B.score(z,B.pick(z,m))}
    out.append(q)
pd.DataFrame(out).to_parquet(R/f"bench_v2_{s}.parquet"); print(s,len(out),"gameweeks")
