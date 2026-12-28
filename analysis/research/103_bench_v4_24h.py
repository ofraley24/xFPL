# 101 for the 24 h version. Run from the xFPL folder.
"""90 plus the v4 research design (99, rec_netA). v3 (88_avail_live + own odds, live-available inputs) under FPL Bench rules next to v1 and v2, as 53_bench_v2. 101_bench_v4.py <season> | report.
report also projects our real 2026-27 bench position: published v1 scores plus the backtest gain. v3 is NOT scored on 2026-27."""
import sys, importlib.util as u; from pathlib import Path; H0=Path("analysis/research").resolve(); sys.path.insert(0,str(H0))
import lib_player as L, numpy as np, pandas as pd, glob
R=L.R; ROOT=H0.parent.parent; SE=["2021-22","2022-23","2023-24","2024-25","2025-26"]
def mod(n,p): s=u.spec_from_file_location(n,p); m=u.module_from_spec(s); s.loader.exec_module(m); return m
if sys.argv[1]=="report":
    x=pd.concat([pd.read_parquet(R/f"bench_v4d_{s}.parquet") for s in SE],ignore_index=True); K=["rmse","mae","ndcg","top15","pts"]; r=np.random.default_rng(0); i=r.integers(0,len(x),(4000,len(x)))
    o=pd.concat([pd.read_parquet(R/f"bench_v2_{s}.parquet") for s in SE],ignore_index=True); print("v1, v2 reproduce 53:",all(np.allclose(x[c],o[c]) for c in o if c!="season")); print(x.groupby("season")[[f"{k}_{m}" for k in K for m in ("live","v2","v3","v4")]].mean().round(3).T.to_string())
    for k in K:
        for m in ("v2","v3","v4"):
            d=(x[f"{k}_{m}"]-x[f"{k}_live"]).to_numpy(); q=np.percentile(d[i].mean(1),[2.5,97.5]); print(f"{k:6s} {x[f'{k}_live'].mean():.3f} -> {m} {x[f'{k}_{m}'].mean():.3f}  {d.mean():+.4f} ({q[0]:+.4f} to {q[1]:+.4f}) weeks better {((d<0) if k in ('rmse','mae') else (d>0)).sum()}/{len(d)}")
    import json; J=json.load(open(ROOT/"data/analysis/fplbench_compare.json")); A=pd.DataFrame(J["all"]); gw=sorted(pd.DataFrame(J["ours"]).gameweek.unique()); A=A[A.gameweek.isin(gw)&(A.provider_slug!="quantfpl-given-start")]
    for k,c,up in (("rmse","rmse",0),("mae","mae",0),("ndcg","ndcg_15",1),("top15","top_15_accuracy",1),("pts","points",1)):
        P=A.pivot_table(index="gameweek",columns="provider_slug",values=c,aggfunc="first").astype(float).dropna(axis=1); q=P.drop(columns="quantfpl"); z=lambda us,th:1+((th>us[:,None]) if up else (th<us[:,None])).sum(1)
        out=[]
        for m in ("live","v2","v3","v4"):
            d=(x[f"{k}_{m}"]-x[f"{k}_live"]).to_numpy(); us=P.quantfpl.mean()+d.mean(); j=r.integers(0,len(P),(4000,len(P))); h=r.integers(0,len(x),(4000,len(P)))
            rk=z(P.quantfpl.to_numpy()[j].mean(1)+d[h].mean(1),q.to_numpy()[j].mean(1)); out.append(f"{m} {us:.3f} rank {z(np.array([us]),q.mean().to_numpy()[None])[0]} (90% {np.percentile(rk,5):.0f}-{np.percentile(rk,95):.0f})")
        print(k,"of",P.shape[1],"|"," | ".join(out))
    sys.exit()
s=sys.argv[1]; assert s in SE
B=mod("b42",ROOT/"analysis/42_bench_flags.py"); F=mod("f43",H0/"43_full.py")
f=pd.read_parquet(ROOT/"data/analysis/availability_flags_predictions.parquet",filters=[("season","==",s),("target_h","==",24)])
k=np.where(f.p_start>1e-9,f.A_start/f.p_start.clip(1e-12),f.A_sub/f.p_sub.clip(1e-12)); f=f.assign(k=np.clip(k,0,1))
v=pd.read_parquet(R/f"avail2_{s}.parquet"); a=pd.read_parquet(L.S/"full_xp.parquet",columns=L.KEY+["xp_start","xp_sub"])
w=pd.concat([pd.read_parquet(q) for q in glob.glob(str(R/f"full_v2_{s}_*.parquet"))])[L.KEY+["xp_start","xp_sub"]].rename(columns={"xp_start":"v_st","xp_sub":"v_su"})
n0=len(f); f=f.merge(v,on=L.KEY,how="left",validate="1:1").merge(a[a.season==s],on=L.KEY,how="left",validate="1:1").merge(w,on=L.KEY,how="left",validate="1:1"); assert len(f)==n0 and f.start.notna().all()
t3=pd.read_parquet(R/f"tmL_{s}.parquet")[L.KEY+["live_learn_s","live_learn_u"]]; od=pd.concat([pd.read_parquet(q) for q in glob.glob(str(R/f"full_v2_odds_{s}_*.parquet"))])[L.KEY+["xp_start","xp_sub"]].rename(columns={"xp_start":"o_st","xp_sub":"o_su"}); f=f.merge(t3,on=L.KEY,how="left",validate="1:1").merge(od,on=L.KEY,how="left",validate="1:1"); assert len(f)==n0 and f.live_learn_s.notna().all(); l4=pd.read_parquet(R/f"lab24_{s}.parquet")[L.KEY+["rec_netA_s","rec_netA_u"]]; f=f.merge(l4,on=L.KEY,how="left",validate="1:1"); assert len(f)==n0 and f.rec_netA_s.notna().all(); c=["xp_start","xp_sub","v_st","v_su","o_st","o_su"]; f[c]=f[c].fillna(0)
g=pd.factorize(f.fixture.astype(str)+f.was_home.astype(str))[0]; n=F.nsub(s)
def bal(ps,pb): ps,pb=ps*f.k,pb*f.k; p=F.balance(ps.to_numpy(float),pb.to_numpy(float),(1-ps-pb).to_numpy(float),g,n); return p[0],p[1]
ls,lb=bal(f.p_start,f.p_sub); ns,nb=bal(f.start,f["sub"]); print(s,"balance check vs live code: mean |dP(start)|",np.abs(ls-f.Ab_start).mean().round(4))
f["live"]=ls*f.xp_start+lb*f.xp_sub; f["v2"]=ns*f.v_st+nb*f.v_su; f["v3"]=f.live_learn_s*f.o_st+f.live_learn_u*f.o_su; f["v4"]=f.rec_netA_s*f.o_st+f.rec_netA_u*f.o_su
pm=pd.read_csv(ROOT/"data/fpl/fpl_player_match.csv",usecols=["season","element","fixture","total_points","minutes","team_id"]); pm=pm[pm.season==s].drop_duplicates(["element","fixture"])
h=pd.read_parquet(ROOT/"data/interim/hist_flags_transfers.parquet",columns=["season","round","target_h","element","best","now_cost","selected_by_percent"]); h=h[h.best&(h.target_h==24)&(h.season==s)]
G=f[["round","element","fixture","position","live","v2","v3","v4"]].merge(pm,on=["element","fixture"],how="left").groupby(["round","element"],as_index=False).agg({"live":"sum","v2":"sum","v3":"sum","v4":"sum","total_points":"sum","minutes":"sum","position":"first","team_id":"first"}).merge(h[["round","element","now_cost","selected_by_percent"]],on=["round","element"])
top=lambda p,y:len(set(np.argsort(-p,kind="stable")[:15])&set(np.argsort(-y,kind="stable")[:15]))/15
def nd(p,y): y=np.maximum(y,0); D=1/np.log2(np.arange(2,17)); return (y[np.argsort(-p,kind="stable")[:15]]*D).sum()/(np.sort(y)[::-1][:15]*D).sum()
out=[]
for r,x in G.groupby("round"):
    o=x[x.selected_by_percent>=1]; z=x[x.now_cost.notna()&x.team_id.notna()].reset_index(drop=True); q={"season":s,"round":r}
    for m in ("live","v2","v3","v4"):
        e=o[m]-o.total_points; p,y=x[m].to_numpy(float),x.total_points.to_numpy(float)
        q|={f"rmse_{m}":np.sqrt((e**2).mean()),f"mae_{m}":e.abs().mean(),f"ndcg_{m}":nd(p,y),f"top15_{m}":top(p,y),f"pts_{m}":B.score(z,B.pick(z,m))}
    out.append(q)
pd.DataFrame(out).to_parquet(R/f"bench_v4d_{s}.parquet"); print(s,len(out),"gameweeks")
