"""Second round of 66: history half-life, count set, weighting. Defensive contributions with every season filled (FBref 2017-18..2023-24, Core-Insights 2024-25, FPL 2025-26). 66_dc_full.py dev | conf | <- dev: folds 2020-21..2024-25 trained on earlier seasons (choose); conf: 2025-26 in blocks."""
import sys; from pathlib import Path; H0=Path(__file__).parent; sys.path.insert(0,str(H0))
src=(H0/"64_dc_filled.py").read_text(encoding="utf8"); pre,rest=src.split("d=L.master(")[0],src[src.index("cb=d.clearances"):src.index("new=(d.season")]
exec(pre); mode=sys.argv[1]; B1=L.mod("b1","analysis/01_build_scorer_assist_dataset.py"); C3=["clearances_blocks_interceptions","tackles","recoveries"]
HC=["L365_f_cbit","L365_f_cbirt","L365_f_min_dc"]; H={}
def build(kind,hl=365.):
    d=L.master("2025-26"); d=d[(d.minutes>0)&(d.position!="GKP")].copy()
    if "e" not in d: d["e"]=d.minutes/90
    ci=pd.read_parquet(L.R/"dc_join_2024-25.parquet"); ci=ci[ci.ok][L.KEY+["cbi_ci","t_all","rec"]]; ci.columns=L.KEY+["a","b","c"]
    if kind!="live":
        src=[ci]
        if kind=="full":
            f=pd.read_parquet(L.R/"dc_fbref.parquet"); f=f[f.season<"2024-25"][L.KEY+["cbi","Tkl_Tackles","Recov"]]; f.columns=L.KEY+["a","b","c"]; src.append(f); d.loc[d.season<"2019-20",C3]=np.nan
        s=pd.concat(src).drop_duplicates(L.KEY); d=d.merge(s,on=L.KEY,how="left")
        for u,v in zip(C3,"abc"): d[u]=d[u].fillna(d[v])
    d["obs"]=d[C3].notna().all(axis=1); o=d.obs.to_numpy(float); cb=(d[C3[0]]+d[C3[1]]).fillna(0)
    d=d.assign(V0=cb*o,V1=(cb+d[C3[2]].fillna(0))*o,V2=d.minutes*o).sort_values(["code","kickoff_time","fixture"]).reset_index(drop=True)
    day=((d.kickoff_time-pd.Timestamp("2010-01-01")).dt.total_seconds()/86400).to_numpy(); out,_,_=B1.decayed_pre(d.code.to_numpy(np.int64),day,d[["V0","V1","V2"]].to_numpy(float),hl)
    g=d.groupby(["code","season","round"],sort=False); later=(g.cumcount()>0).to_numpy(); fc=.5**((d.kickoff_time-g.kickoff_time.transform("first")).dt.total_seconds().to_numpy()/86400/hl)
    for j,c in enumerate(["L365_f_cbit","L365_f_cbirt","L365_f_min_dc"]): z=pd.Series(out[:,j]); fst=z.groupby([d.code,d.season,d["round"]]).transform("first").to_numpy(); d[c]=np.where(later,fst*fc,out[:,j])
    H[(kind,hl)]=d[L.KEY+HC].copy(); d=d[d.obs].reset_index(drop=True); ns={"d":d,"np":np,"pd":pd,"L":L,"minimize":minimize,"gammaln":gammaln,"digamma":digamma,"nbinom":nbinom}; exec(rest,ns); return ns["d"],ns["run"]
Dl,run=build("live"); Dc,_=build("ci"); Df,_=build("full"); D7,_=build("ci",200.); D2,_=build("full",200.); D1,_=build("full",120.); DL2,_=build("live",200.)
Y=lambda t:t.season.str[:4].astype(int).to_numpy()
pp={"perpos":True}
V={"live":(Dl,None,"2016",{}),"live hist200":(DL2,None,"2016",{}),"+24-25 hist365":(Dc,None,"2016",{}),"+24-25 hist200":(D7,None,"2016",{}),"full hist365":(Df,1.5,"2017",{}),"full hist200":(D2,1.5,"2017",{}),"full hist120":(D1,1.5,"2017",{}),"full hist200 perpos":(D2,1.5,"2017",pp),"full hist120 perpos":(D1,1.5,"2017",pp),"full hist200 hl0.7":(D2,.7,"2017",{}),"full hist200 hl0.4":(D2,.4,"2017",{}),"full hist200 k3":(D2,1.5,"2017",{"k":3}),"full hist200 k8":(D2,1.5,"2017",{"k":8})}
R=[]
F=[(s,1,50) for s in ("2020-21","2021-22","2022-23","2023-24","2024-25")] if mode=="dev" else [("2025-26",a,b) for a,b in ((1,4),(5,8),(9,13),(14,18),(19,23),(24,28),(29,33),(34,38))]
ref=Df
for ts,a,b in F:
    for n,(d,hl,win,kw) in V.items():
        y=int(ts[:4]); tr=d[(d.season<ts)|((d.season==ts)&(d["round"]<a))]; tr=tr[Y(tr)>=(int(win) if isinstance(win,str) else y-win)]
        te=ref[(ref.season==ts)&ref["round"].between(a,b)]; te=te[te.started==1]
        hk={id(Dl):("live",365.),id(Dc):("ci",365.),id(Df):("full",365.),id(D7):("ci",200.),id(D2):("full",200.),id(D1):("full",120.),id(DL2):("live",200.)}[id(d)]
        te=te.drop(columns=HC).merge(H[hk],on=L.KEY,how="left",validate="1:1")
        w=np.ones(len(tr)) if hl is None else .5**((y-Y(tr))/hl); p,m=run(tr,te,w,**kw)
        R.append(te[["season","round","fixture","position","hit"]].assign(v=n,p=np.clip(p,1e-5,1-1e-5),blk=f"{ts} {a}" if mode=="conf" else ts))
R=pd.concat(R); R["ll"]=-np.where(R.hit==1,np.log(R.p),np.log(1-R.p)); base=R[R.v=="live"]; print(mode,len(base),"starts")
P=R.pivot_table(index="v",columns="blk",values="ll",sort=False); T=pd.DataFrame({"ll":R.groupby("v",sort=False).ll.mean()}); T["better"]=(P.lt(P.loc["live"],axis=1)).sum(axis=1)
for q in ("DEF","MID","FWD"): z=R[R.position==q].groupby("v"); T["a/p "+q]=z.hit.sum()/z.p.sum()
u,i=np.unique(base.season+"_"+base.fixture.astype(str),return_inverse=True); rg=np.random.default_rng(0).integers(0,len(u),(1000,len(u))); c=np.bincount(i)
for n in T.index: q=np.bincount(i,R[R.v==n].ll.to_numpy()-base.ll.to_numpy()); z=q[rg].sum(1)/c[rg].sum(1); T.loc[n,["d","lo","hi"]]=[q.sum()/c.sum(),*np.percentile(z,[2.5,97.5])]
pd.set_option("display.width",260); print(T.round(4).to_string()); print(P.round(4).to_string())
