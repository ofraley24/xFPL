"""RESEARCH. Step 2, line-up adjustments S, P and M of docs/BETFAIR_PLAN.md (designs fixed in its log). To 2024-25 only."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent)); from betfair_lib import *; import lib_team as T; from scipy.optimize import minimize, minimize_scalar
x=rates(); x["lam"]=np.where(x.season=="2024-25",x.lam_bf30,x.lam_close); TM=["season","fixture","home"]; tid=x.groupby(TM).ngroup().to_numpy(); S1=SE[1:]
fin=lambda m:x[x.season.isin(S1)].reset_index(drop=True) if m is None else x[x.season.isin(S1)&m].reset_index(drop=True)
def verdict(d,g): t=ci(d,g); return "KEPT" if t[1]>0 else "not kept"
x["base"]=x.g_pre
# S
def share(col,out):
    s=np.bincount(tid,x[col]); r=np.log(x.lam/s[tid]).to_numpy(); g=x[col].to_numpy(); x[out]=g; y=x.goals_scored.to_numpy(); W=[]
    for t in S1:
        a=(x.season<t).to_numpy(); mu=np.average(r[a],weights=g[a]); f=lambda w:-(y[a]*w*(r[a]-mu)-g[a]*np.exp(w*(r[a]-mu))).sum(); w=minimize_scalar(f,bounds=(-2,3),method="bounded").x; b=(x.season==t).to_numpy(); x.loc[b,out]=g[b]*np.exp(w*(r[b]-mu)); W.append(round(w,2))
    x["z_"+out]=r; return W
print("S: weights by season",share("base","S")); z=fin(None); d=compare(z,"S","base","S minus base"); vS=verdict(d,z.gw); print("  ",vS); cur="S" if vS=="KEPT" else "base"
q=pd.qcut(z.z_S,5,labels=False); print("   scored/expected by fifth of z (low = strong XI for the team total): base",[round(a.goals_scored.sum()/a.base.sum(),3) for _,a in z.groupby(q)],"S",[round(a.goals_scored.sum()/a.S.sum(),3) for _,a in z.groupby(q)])
# P
a=pd.read_parquet(R/"apps.parquet",columns=K+["position","was_home","started","value","L180_pen_att","L540_pen_att","tgt_pen_att","tgt_pen_goals"]); a=a[(a.started==1)&(a.position!="GKP")&(a.season<="2024-25")].reset_index(drop=True); a["home"]=a.was_home.astype(bool)
Xp=np.column_stack([np.log(a.L180_pen_att+.1),np.log(a.L540_pen_att+.1),np.log(a.value),a.position=="MID",a.position=="FWD"]).astype(float); t_=a.groupby(TM).ngroup().to_numpy(); n_=a.tgt_pen_att.to_numpy()
def soft(b): e=Xp@b; e=np.exp(e-e.max()); return e/np.bincount(t_,e)[t_]
m=T.matches(); m=m[m.fixture.notna()&(m.season<="2024-25")].astype({"fixture":int}); tg=m.groupby("season")[["pre_h","pre_a"]].sum().sum(axis=1); pg=a.groupby("season").tgt_pen_goals.sum(); a["pi"]=np.nan; a["rho"]=np.nan
for t in S1:
    k=(a.season<t).to_numpy(); has=k&(n_>0)
    def nll(b): return -(n_[has]*np.log(soft(b)[has])).sum()+.01*(b@b)
    b=minimize(nll,np.zeros(5),method="BFGS").x; c=(a.season==t).to_numpy(); a.loc[c,"pi"]=soft(b)[c]; a.loc[c,"rho"]=pg[pg.index<t].sum()/tg[(tg.index<t)&(tg.index>="2016-17")].sum()
    h=c&(n_>0); print(f"P {t}: logit {b.round(2).tolist()} rho {a.rho[c].iloc[0]:.3f}  taker's mean probability {np.average(a.pi[h],weights=n_[h]):.2f}")
x=x.merge(a[K+["pi","rho","tgt_pen_goals"]],on=K,how="left",validate="1:1"); x["penP"]=x.rho*x.lam*x.pi
scale=np.where(x[cur]>0,x[cur]/x.base,1); x["P"]=np.where(x.pi.notna(),np.maximum(x[cur]-x.pen_pre*scale,1e-4)+x.penP,x[cur])
z=fin(None); d=compare(z,"P",cur,f"P minus {cur}"); v=verdict(d,z.gw); print("  ",v,"  penalty goals: actual",z.tgt_pen_goals.sum(),"model",round(z.pen_pre.sum(),1),"P",round(z.penP.sum(),1))
pl=lambda y,l:(y*np.log(l)-l).to_numpy(); print("   penalty goals only, Poisson log-likelihood",F(ci(pl(z.tgt_pen_goals,z.penP.clip(lower=1e-6))-pl(z.tgt_pen_goals,z.pen_pre.clip(lower=1e-6)),z.gw))); cur="P" if v=="KEPT" else cur
# M
l=pd.read_parquet(R/"tm_lineups.parquet",columns=["game_id","player_id","club_id","type"]); fx=pd.read_parquet(R/"tm_fixture_xw.parquet"); w=pd.read_parquet(R/"tm_player_xw.parquet")[["code","player_id"]]
ma=pd.read_parquet(R.parent/"analysis/master.parquet",columns=K+["code","position","was_home","value","started"],filters=[("season",">=","2020-21"),("season","<=","2024-25")]); ma["home"]=ma.was_home.astype(bool); ma=ma.merge(fx[["season","fixture","game_id"]],on=["season","fixture"]).merge(w.drop_duplicates("code"),on="code")
be=ma[ma.position!="GKP"].merge(l[l.type=="substitutes"][["game_id","player_id"]].drop_duplicates(),on=["game_id","player_id"]); be=be[be.started==0]
g1=be.groupby(TM+["position"]).value.agg(["size","max"]).reset_index(); g2=be[be.position.isin(["MID","FWD"])].groupby(TM).size().rename("att").reset_index()
x=x.merge(ma[K+["value"]],on=K,how="left").merge(g1,on=TM+["position"],how="left").merge(g2,on=TM,how="left"); print("M: bench players matched per team",round(len(be)/be.groupby(TM).ngroups,2),"by season",be.groupby("season").size().div(760).round(2).to_dict())
x["size"]=x["size"].fillna(0); x["att"]=x.att.fillna(0); x["rel"]=np.where(x["size"]>0,np.log(x["max"]/x.value),-1.); x["M"]=x[cur]; x["mh"]=x.m_pre; Z=lambda d:D(d.m_pre,d["size"],d.rel.fillna(-1.),d.att)
for t in S1:
    k=(x.season<t).to_numpy(); c=(x.season==t).to_numpy(); b=np.linalg.lstsq(Z(x[k]),x.minutes[k].to_numpy(float),rcond=None)[0]; h=np.clip(Z(x[c])@b,20,95); x.loc[c,"mh"]=h; x.loc[c,"M"]=x.loc[c,cur]*h/x.m_pre[c]; print(f"M {t}: const, model minutes, same-position bench, dearest relative, attackers",b.round(2).tolist())
z=fin(None); d=compare(z,"M",cur,f"M minus {cur}"); v=verdict(d,z.gw); e0,e1=((z.minutes-z.m_pre)**2),((z.minutes-z.mh)**2); print("  ",v,f"  minutes: rmse {e0.mean()**.5:.3f} -> {e1.mean()**.5:.3f}, mean actual {z.minutes.mean():.1f} model {z.m_pre.mean():.1f} fitted {z.mh.mean():.1f}"); cur="M" if v=="KEPT" else cur
print("\nkept:",cur); y=price(x[x.season=="2024-25"].reset_index(drop=True)); [blend(y,g,n) for g,n in (("base","B (base)"),("S","S"),("P","P"),("M","M"))]
x.drop(columns=["size"]).to_parquet(B/"adjusted_dev.parquet",index=False)
