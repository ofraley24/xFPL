"""RESEARCH. Betfair study round 2, E (rules in docs/BETFAIR_PLAN.md): bet hours before the line-ups, knowing nothing later. Seasons 2021-22 to 2024-25."""
import sys,io,contextlib; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent)); from betfair_lib import *
src=(Path(__file__).parent/"124_betfair_early.py").read_text(encoding="utf8"); G={"__file__":__file__,"__name__":"q"}; exec(src.split("def run(")[0],G); LAD,near,ev,t0=G["LAD"],G["near"],G["ev"],None; exec("def rs("+src.split("def rs(")[1].split("z,M,w=")[0],G); line=G["line"]
SS=["2021-22","2022-23","2023-24","2024-25"]
s=pd.read_parquet(B/"scorer_prices.parquet",filters=[("season","in",SS)]); s=s[(s.position!="GKP")&s.element.notna()]
a=pd.read_parquet(B/"adjusted_dev.parquet"); m=pd.concat([__import__("lib_player").master(q)[lambda d,q=q:d.season==q] for q in ["2020-21"]+SS]); m=m.loc[:,~m.columns.duplicated()][K+["code","kickoff_time","minutes","started","was_home"]]; m["ko"]=pd.to_datetime(m.kickoff_time,utc=True).dt.tz_localize(None)
h=a.merge(m[K+["code","ko"]],on=K,validate="1:1"); h["sh"]=h.M/h.lam; h=h.sort_values("ko"); h["r5"]=h.groupby("code").sh.transform(lambda v:v.rolling(5,min_periods=2).mean()); team=a.groupby(["season","fixture","home"]).lam_pre.first().reset_index().rename(columns={"home":"was_home"})
z=s.drop(columns=["code","was_home"],errors="ignore").merge(m,on=K,validate="m:1").merge(team,on=["season","fixture","was_home"]).sort_values("ko"); z=pd.merge_asof(z,h[["ko","code","r5"]].rename(columns={"ko":"kh"}),left_on="ko",right_on="kh",by="code",allow_exact_matches=False)
L=[]
for q in SS: d=pd.read_parquet(R/f"lab24_{q}.parquet"); L.append(d)
L=pd.concat(L); v=[c[:-2] for c in L if c.endswith("_s")]; pick=[c for c in v if "net" in c] or v; print("availability variants",v,"used",pick[-1]); z=z.merge(L[K+[pick[-1]+"_s",pick[-1]+"_u"]].set_axis(K+["ps","pu"],axis=1),on=K,how="left")
n0=len(z); z=z[z.r5.notna()&z.ps.notna()&(z.ps+z.pu>.02)].reset_index(drop=True); z["y"]=(z.result=="WINNER").astype(int); z["void"]=(z.result=="REMOVED")|(z.minutes==0); z["gw"]=z.season+"_"+z["round"].astype(str); z["w"]=z.ps/(z.ps+z.pu)
g=z.r5*z.lam_pre; z["mod"]=lg((z.w*P(g)+(1-z.w)*P(.3*g)).clip(1e-4,.95)); print(f"listed {n0}, with rate and availability {len(z)}; void {z.void.mean():.0%}, started {(z.started==1).mean():.0%}")
t=pd.read_parquet(B/"ticks.parquet",filters=[("market","in",z.market.unique().tolist())]).sort_values("min",kind="stable")
def run(T,W,ticks=2,col="mod",thr=.03):
    a=t[(t["min"]<=-T)].groupby(["market","sel"]).agg(pt=("price","last"),mt=("min","last")).reset_index(); n=t[(t["min"]>=-T+1)&(t["min"]<=-T+W)].groupby(["market","sel"]).agg(pn=("price","first"),mn=("min","first")).reset_index()
    x=z.merge(a,on=["market","sel"]).merge(n,on=["market","sel"],how="left").reset_index(drop=True); f=x["mod"] if col!="shuf" else x.groupby(["season","fixture","was_home"])["mod"].transform(lambda v:np.random.default_rng(0).permutation(v.to_numpy())); q=lg(1/x.pt.to_numpy()); ag=np.log1p(np.abs(-T-x.mt.to_numpy()).clip(0,3000))/8; X=D(q,ag,q*ag,x.w) if col=="none" else D(f,q,ag,f*ag,q*ag,x.w)
    ok=(~x.void&x.p0.notna()&(x.pt/x.p0<8)&(x.p0/x.pt<8)).to_numpy(); c=lg(1/x.p0.fillna(5).to_numpy()); y=x.y.to_numpy(); se=x.season.to_numpy(); fair=np.empty(len(x)); cl=np.empty(len(x)); co=[]
    for k in SS: j=se==k; r=ok&~j; b=np.linalg.lstsq(X[r],c[r],rcond=None)[0]; w=fit(D(c[r]),y[r]); fair[j]=sg(D(X[j]@b)@w); cl[j]=sg(D(c[j])@w); e=ok&j; co.append(np.corrcoef((X@b-q)[e],(c-q)[e])[0,1])
    i=near(x.pt); b,l=LAD[np.maximum(i-ticks,0)],LAD[np.minimum(i+ticks,len(LAD)-1)]; eb,el=ev(fair,b,1),ev(fair,l,-1); x["side"]=np.where(np.maximum(eb,el)<=thr,0,np.where(eb>=el,1,-1)); want=(x.side!=0).to_numpy(); k=want&x.pn.notna().to_numpy(); o=x[k].copy(); i=near(o.pn); o["odds"]=np.where(o.side==1,LAD[np.maximum(i-ticks,0)],LAD[np.minimum(i+ticks,len(LAD)-1)])
    o["clv"]=ev(cl[k],o.odds.to_numpy(),o.side.to_numpy()); o["net"]=np.where(o.side==1,np.where(o.y==1,o.odds-1,-1.),np.where(o.y==1,-1.,1/(o.odds-1))); nv=o.void.mean(); o["okc"]=ok[k]; o=o[~o.void]; miss=(~o.okc).mean(); H=o.groupby(["season","fixture"]).net.transform("sum"); Wn=o.net.clip(lower=0).groupby([o.season,o.fixture]).transform("sum"); o["net"]-=np.where(H>0,.02*H*o.net.clip(lower=0)/Wn.where(Wn>0,1),0); o.loc[~o.okc,"clv"]=0.; return x,o,want.sum(),co,nv,miss
x,M,w,co,nv,mi=run(240,150); print(f"at 240 min: {len(x)} priced players; foresees the move to the last price, correlation by season {np.round(co,2)}; bets void {nv:.0%}, without a last price {mi:.0%} (counted as 0 at closing price)"); print("\nMAIN"); line("model, 2 ticks",M,w)
for n,c in (("control, no model","none"),("placebo, model shuffled","shuf")): line(n,run(240,150,col=c)[1])
print("\ndiagnosis"); [line(f"{T} min, {k} ticks",run(T,W,k)[1]) for T,W in ((1440,720),(240,150),(120,40)) for k in (0,1,2)]
for c in ("season","side","started"): [line(f"main, {c} {k}",o) for k,o in M.groupby(c)]
line("without the 5 best results",M.sort_values("net").iloc[:-5]); M.to_parquet(B/"prelineup_dev.parquet",index=False)
