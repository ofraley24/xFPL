"""How much could each kind of outside information give? Oracles on dev seasons, players owned >= 1%, live flags applied."""
import sys,glob; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd
F=L.mod("f43","analysis/research/43_full.py"); R=L.R; O=[]
for s in ["2021-22","2022-23","2023-24","2024-25"]:
    f=pd.read_parquet(L.ROOT/"data/analysis/availability_flags_predictions.parquet",filters=[("season","==",s),("target_h","==",24)])
    k=np.where(f.p_start>1e-9,f.A_start/f.p_start.clip(1e-12),f.A_sub/f.p_sub.clip(1e-12)); f=f.assign(k=np.clip(k,0,1))
    v=pd.read_parquet(R/f"avail2_{s}.parquet"); w=pd.concat([pd.read_parquet(q) for q in glob.glob(str(R/f"full_v2_{s}_*.parquet"))])
    f=f[L.KEY+["was_home","k"]].merge(v,on=L.KEY,validate="1:1").merge(w[L.KEY+["round","position","minutes","started","total_points","xp_start","xp_sub","e_minutes_start"]],on=L.KEY,validate="1:1")
    g=pd.factorize(f.fixture.astype(str)+f.was_home.astype(str))[0]
    ps,pb=f.start*f.k,f["sub"]*f.k; a,b,_=F.balance(ps.to_numpy(float),pb.to_numpy(float),(1-ps-pb).to_numpy(float),g,F.nsub(s))
    f["ps"],f["pb"]=a,b; O.append(f)
x=pd.concat(O).merge(pd.read_parquet(R/"extra.parquet",columns=L.KEY+["own"]),on=L.KEY)
od=pd.concat([pd.read_parquet(R/f"part_v2_odds_{s}.parquet")[["fixture","element","season","xp"]].rename(columns={"xp":"xo"}) for s in x.season.unique()]); x=x.merge(od,on=L.KEY,how="left")
x["base"]=x.ps*x.xp_start+x.pb*x.xp_sub
st,pl=x.started==1,x.minutes>0
x["perfect lineup"]=np.where(st,x.xp_start,np.where(pl,x.xp_sub,0))
x["perfect lineup+odds"]=np.where(st&x.xo.notna(),x.xo,x["perfect lineup"])
x["odds"]=np.where(st&x.xo.notna(),x.ps*x.xo+x.pb*x.xp_sub,x.base)   # starters only
z=x[x.own>=.01]; print(len(z),"rows;",z.season.unique())
for c in ("base","odds","perfect lineup","perfect lineup+odds"): print(f"{c:22s}",{k:round(v,4) for k,v in L.metrics(z,c).items()})
q=z[z.started==1]; print("starters n",len(q),"var pts",q.total_points.var().round(3))
for c in ("xp_start","xo"): print(c,np.round(((q[c]-q.total_points)**2).mean(),4), "explained %",round(100*(1-((q[c]-q.total_points)**2).mean()/q.total_points.var()),2))
y=(x.started==1).astype(float); P=x.ps.clip(1e-4,1-1e-4); print("start log loss all",-(y*np.log(P)+(1-y)*np.log(1-P)).mean().round(4)); 
y,P=y[z.index],P[z.index]; ll=-(y*np.log(P)+(1-y)*np.log(1-P)); print("start log loss own>=1%",ll.mean().round(4)); 
b=pd.cut(P,[0,.05,.2,.4,.6,.8,.9,.95,1]); print(pd.DataFrame({"n":y.groupby(b).size(),"share of start LL":(ll.groupby(b).sum()/ll.sum()).round(3),"p":P.groupby(b).mean().round(3),"act":y.groupby(b).mean().round(3)}))
x.to_parquet(R/"headroom.parquet",index=False)
