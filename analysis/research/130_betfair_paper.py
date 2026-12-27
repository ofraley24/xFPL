"""RESEARCH. Paper test: lays after the line-ups, scored from our own Betfair recordings and archived forecasts (rule in docs/BETFAIR_PLAN.md, as changed 2026-12-27: model edge 3% to 9%). Places no bets.
    130_betfair_paper.py            score every recorded match whose result is in the master table -> data/research/betfair/paper_bets.parquet (the rule's bets)
                                    and paper_all.parquet (every listed player, back and lay, at 55, 45, 30, 15 and 5 minutes: price, money, model edge, outcome)
    130_betfair_paper.py fit        fit and freeze the numbers (done once; refuses if the rule file exists)
    130_betfair_paper.py selftest   replay 2024-25 matches as if recorded, and compare with a direct calculation"""
import sys,json,gzip,importlib.util as iu; from pathlib import Path; HERE=Path(__file__).resolve().parent; sys.path.insert(0,str(HERE)); from betfair_lib import *
ROOT=HERE.parents[1]; RULE=HERE/"betfair_paper_rule.json"; SEASON="2026-27"; TM=["fixture","was_home"]
def fit_rule():
    if RULE.exists(): sys.exit("the rule file exists: it is frozen until the verdict")
    x=rates(); assert x.season.max()=="2024-25"; g=x.groupby(["season","fixture","home"]).g_pre.transform("sum"); r=np.log(x.lam_pre/g).to_numpy(); e=x.g_pre.to_numpy(); y=x.goals_scored.to_numpy(); mu=np.average(r,weights=e)
    from scipy.optimize import minimize_scalar; w=minimize_scalar(lambda w:-(y*w*(r-mu)-e*np.exp(w*(r-mu))).sum(),bounds=(-2,3),method="bounded").x
    x["mod"]=lg(P(e*np.exp(w*(r-mu)))); s=pd.read_parquet(B/"scorer_prices.parquet",columns=K+["market","sel","p0"],filters=[("season",">=","2021-22"),("season","<=","2024-25")]); z=x.merge(s,on=K)
    t=pd.read_parquet(B/"ticks.parquet",filters=[("market","in",z.market.unique().tolist())]).sort_values("min",kind="stable"); z=z.merge(t[t["min"]<=-55].groupby(["market","sel"]).price.last().rename("pt"),on=["market","sel"]); z=z[z.p0.notna()&(z.pt/z.p0<8)&(z.p0/z.pt<8)]
    q,c=lg(1/z.pt.to_numpy()),lg(1/z.p0.to_numpy()); L=lambda X:np.linalg.lstsq(X,c,rcond=None)[0].tolist()
    d={"fitted":"2026-12-27","seasons":"2020-21 to 2024-25","rows":len(z),"S_weight":float(w),"S_centre":float(mu),"close_from_model_and_price":L(D(z["mod"],q)),"close_from_price":L(D(q)),"calibration_of_close":fit(D(c),z.y.to_numpy()).tolist(),
       "decide":[55,50],"bet_within":3,"min_odds":2.5,"edge":[.03,.09],"commission":.02,"min_size":10}; RULE.write_text(json.dumps(d,indent=1)); print(json.dumps(d,indent=1))
LAD=np.unique(np.round(np.concatenate([np.arange(a,b,c) for a,b,c in ((1.01,2,.01),(2,3,.02),(3,4,.05),(4,6,.1),(6,10,.2),(10,20,.5),(20,30,1),(30,50,2),(50,100,5),(100,1000.1,10))]),2)); TIMES=(55,45,30,15,5)
EDGE=[-9,0,.03,.09,.2,9]; EDGE_N=["below 0","0-3%","3-9%","9-20%","over 20%"]; ODDS=[1,2.5,5,10,1001]; ODDS_N=["under 2.5","2.5-5","5-10","over 10"]
def tick(p): p=np.asarray(p,float); return np.where(np.isnan(p),np.nan,np.abs(LAD[:,None]-np.nan_to_num(p)[None]).argmin(0))
def back_ev(p,o,c): return p*(o-1)*(1-c)-(1-p)
def lay_ev(p,o,c): return (1-p)/(o-1)*(1-c)-p
def bets(cap,st,Q,pick="rule"):
    """cap: captures of starters (fixture, element, m = minutes to kick-off, ltp, lay, size), st: starters (fixture, element, was_home, e_goals, lam, y, gw). -> bets
    pick: rule (raw model edge in the band), big (above the band), all (every starter), first (the replaced rule: edge after blending with the price)"""
    st=st.copy(); r=np.log(st.lam/st.groupby(TM).e_goals.transform("sum")); st["mod"]=lg(P(st.e_goals*np.exp(Q["S_weight"]*(r-Q["S_centre"])))); cap=cap.sort_values("m",ascending=False,kind="stable"); k=["fixture","element"]
    a=cap[(cap.m<=Q["decide"][0])&(cap.m>=Q["decide"][1])]; first=a.groupby("fixture").m.max().rename("m0"); a=a.merge(first,on="fixture"); a=a[a.m==a.m0]
    n=cap.merge(first,on="fixture"); n=n[(n.m<n.m0)&(n.m>=n.m0-Q["bet_within"])]; nx=n.groupby("fixture").m.max().rename("m1"); n=n.merge(nx,on="fixture"); n=n[n.m==n.m1]
    c=cap[(cap.m>=0)&cap.ltp.notna()].drop_duplicates(k,keep="last"); z=a[k+["m","ltp","lay"]].merge(st,on=k).merge(n[k+["m","lay","size"]].rename(columns={"m":"m_bet","lay":"odds"}),on=k,how="left").merge(c[k+["ltp"]].rename(columns={"ltp":"close"}),on=k,how="left"); z=z[z.ltp.notna()&z.lay.notna()].reset_index(drop=True)
    q=lg(1/z.ltp.to_numpy(float)); b=Q["close_from_model_and_price"]; w=np.array(Q["calibration_of_close"]); z["fair"]=sg(D(D(z["mod"],q)@np.array(b))@w); z["exp"]=lay_ev(sg(z["mod"]) if pick!="first" else z.fair,z.lay,Q["commission"]); lo,hi={"rule":Q["edge"],"big":(Q["edge"][1],9),"all":(-9,9),"first":(Q["edge"][0],9)}[pick]
    z["want"]=(z.ltp>=Q["min_odds"])&(z.exp>=lo)&(z.exp<hi); o=z[z.want&z.odds.notna()&(z["size"]>=Q["min_size"])&z.close.notna()].copy(); o["clv"]=lay_ev(sg(D(lg(1/o.close.to_numpy(float)))@w),o.odds,Q["commission"]); o["net"]=np.where(o.y==1,-1.,1/(o.odds-1))
    G=o.groupby("fixture").net.transform("sum"); W=o.net.clip(lower=0).groupby(o.fixture).transform("sum"); o["net"]-=np.where(G>0,Q["commission"]*G*o.net.clip(lower=0)/W.where(W>0,1),0); return z,o
def model(st,Q):
    r=np.log(st.lam/st.groupby(TM).e_goals.transform("sum")); return P(st.e_goals*np.exp(Q["S_weight"]*(r-Q["S_centre"])))
def everything(cap,st,Q):
    """Every listed player, both sides, at each time. Decision at the first capture in the 5 minutes from T, price taken at the next one. Model edge for starters only. No filter on edge, odds or money."""
    st=st.copy(); st["p"]=model(st,Q); k=["fixture","element"]; cap=cap.sort_values("m",ascending=False,kind="stable"); w=np.array(Q["calibration_of_close"]); c_=Q["commission"]; O=[]
    c=cap[(cap.m>=0)&cap.ltp.notna()].drop_duplicates(k,keep="last")[k+["ltp"]].rename(columns={"ltp":"close"})
    for T in TIMES:
        a=cap[(cap.m<=T)&(cap.m>T-5)&(cap.m>=0)]; a=a[a.m==a.groupby("fixture").m.transform("max")]; n=cap.merge(a.groupby("fixture").m.max().rename("m0"),on="fixture"); n=n[(n.m<n.m0)&(n.m>=n.m0-Q["bet_within"])&(n.m>=0)]; n=n[n.m==n.groupby("fixture").m.transform("max")]
        z=a[k+["m","ltp","back","lay","backs","lays"]].merge(n[k+["m","back","back_size","lay","size"]].rename(columns={"m":"m_bet","back":"b1","lay":"l1","size":"lay_size"}),on=k,how="left").merge(c,on=k,how="left").merge(st[k+["was_home","position","gw","y","p"]],on=k,how="left")
        z["spread"]=tick(z.lay)-tick(z.back); z["lay_from_last"]=tick(z.lay)-tick(z.ltp); z["back_from_last"]=tick(z.ltp)-tick(z.back); fair=np.where(z.close.notna(),sg(D(lg(1/z.close.fillna(5).to_numpy()))@w),np.nan)
        for side,q,o,sz,lv,ev in (("back","back","b1","back_size","backs",back_ev),("lay","lay","l1","lay_size","lays",lay_ev)):
            v=z[k+["gw","position","p","y","m","m_bet","ltp","close","spread"]].assign(time=T,side=side,starter=z.p.notna(),offered=z[q],odds=z[o],money=z[sz],from_last=z[f"{side}_from_last"]); v["edge"]=ev(z.p,z[q],c_); v["clv"]=ev(fair,z[o],c_)
            v["net"]=np.where(z.y.isna()|z[o].isna(),np.nan,np.where(z.y==1,(z[o]-1)*(1-c_) if side=="back" else -1.,-1. if side=="back" else (1-c_)/(z[o]-1)))
            v["money_at_3"]=[np.nan if np.isnan(p) else sum(x[1] for x in l if ev(p,x[0],c_)>=.03) for p,l in zip(z.p,z[lv])]; O.append(v)      # stake that could be matched at once with an edge of 3% or more, best 3 prices
    a=pd.concat(O,ignore_index=True); a["edge_band"]=pd.cut(a.edge,EDGE,labels=EDGE_N,right=False); a["odds_band"]=pd.cut(a.offered,ODDS,labels=ODDS_N,right=False); return a
def opportunities(a):
    nf=a.fixture.nunique(); print(f"\nALL SELECTIONS, {nf} matches (to describe, not to judge: anything found here needs new matches to test)"); s_=a[a.starter]
    print("\ngap between back and lay, in ticks, starters (median); share with both prices"); q=s_[s_.side=="lay"]; print(pd.concat([q.pivot_table(index="odds_band",columns="time",values="spread",aggfunc="median",observed=True)[[t for t in TIMES if t in set(q.time)]],q[q.time==55].groupby("odds_band",observed=True).from_last.median().rename("lay above last trade, 55 min")],axis=1).round(1).to_string()); print("  priced on both sides:",{int(t):f"{g.spread.notna().mean():.0%}" for t,g in q.groupby("time",sort=False)})
    def tab(key,b): g=b[b.odds.notna()].groupby(key,observed=True); return pd.DataFrame({"per match":g.size()/nf,"median money":g.money.median(),"money at 3%+ edge":g.money_at_3.median(),"at closing price %":g.clv.mean()*100,"real %":g.net.mean()*100,"bets":g.size()}).round(1).to_string()
    print("\nby side and model edge, 55 minutes"); print(tab(["side","edge_band"],s_[s_.time==55])); v=s_[(s_.edge>=.03)&(s_.edge<.09)]
    if len(v): print("\nmodel edge 3-9%: by time"); print(tab(["side","time"],v)); print("\nmodel edge 3-9%, 55 minutes: by odds, then position"); [print(tab(["side",c],v[v.time==55])) for c in ("odds_band","position")]
def rs(o,c):
    a=o.groupby("gw")[c].agg(["sum","size"]).to_numpy(); j=np.random.default_rng(0).integers(0,len(a),(4000,len(a))); r=a[j,0].sum(1)/a[j,1].sum(1); return f"{o[c].mean():+.1%} ({np.percentile(r,2.5):+.1%}, {np.percentile(r,97.5):+.1%})"
def report(z,o,n): print(f"{n:28s} starters priced {len(z)}, wanted {int(z.want.sum())}, bets {len(o)}"+(f"; at closing price {rs(o,'clv')}, real {rs(o,'net')}, profit {o.net.sum():+.2f}" if o.gw.nunique()>1 else f"; at closing price {o.clv.mean():+.1%}, real {o.net.mean():+.1%}" if len(o) else ""))
def recordings(folder):
    """Our files -> scorer captures before the match went in-play."""
    R_=[]
    for f in sorted(Path(folder).glob("*.jsonl.gz")):
        with gzip.open(f,"rt",encoding="utf8") as h:
            for l in h:
                j=json.loads(l)
                if j["type"]!="TO_SCORE" or j["inplay"] or j["status"]!="OPEN": continue
                R_+=[(j["event"],j["ko"],j["min_to_ko"],x["id"],x["name"],x["back"],x["lay"],x["ltp"],*(x["lay"][0] if x["lay"] else (None,None)),*(x["back"][0] if x["back"] else (None,None))) for x in j["runners"] if x["status"]=="ACTIVE"]
    return pd.DataFrame(R_,columns=["event","ko","m","sel","name","backs","lays","ltp","lay","size","back","back_size"]).astype({k:float for k in("ltp","lay","size","back","back_size")})
def load(name): s=iu.spec_from_file_location("m",HERE/name); m=iu.module_from_spec(s); s.loader.exec_module(m); return m
def link(rec,M,names):
    """Event -> fixture by kick-off and names; selection -> element: the code known from the historic files, else the best name in the two squads (110's rules)."""
    b=load("110_betfair_build.py"); known=pd.read_parquet(B/"players.parquet").set_index("sel").code.to_dict(); M=M.merge(names,on="code",how="left"); M["k"]=pd.to_datetime(M.kickoff_time,utc=True); ev,pl,un={},{},[]
    for (e,ko),g in rec.groupby(["event","ko"]):
        r=g[["sel","name"]].drop_duplicates("sel"); c=M[(M.k-pd.Timestamp(ko)).abs()<pd.Timedelta(hours=2)]; v={f:len({known.get(s) for s in r.sel}&set(q.code))+len({b.nz(n) for n in r.name}&set(q.full)) for f,q in c.groupby("fixture")}
        if not v or max(v.values())<8: print(f"  {e} {ko}: result not in the master table yet, or no fixture found"); continue
        f=max(v,key=v.get); q=c[c.fixture==f]; ev[(e,ko)]=f; by=q.set_index("code").element.to_dict()
        for s,n in r.itertuples(index=False):
            if known.get(s) in by: pl[(e,ko,s)]=by[known[s]]; continue
            a=np.array([b.sim(b.nz(n),x,y) for x,y in zip(q.full,q.web)]); o=np.sort(a)
            if o[-1]>=.75 and o[-1]-o[-2]>.05: pl[(e,ko,s)]=q.element.to_numpy()[a.argmax()]
            else: un.append(n)
    if un: print("  runners without an FPL player:",sorted(set(un)))
    i=list(zip(rec.event,rec.ko)); return rec.assign(fixture=[ev.get(k) for k in i],element=[pl.get((*k,s)) for k,s in zip(i,rec.sel)]).dropna(subset=["fixture","element"]).astype({"fixture":int,"element":int})
def forecast(gw):
    """Last review forecast made before the deadline: v4, else v3."""
    for d in ("forecasts_v4","forecasts_v3"):
        for f in sorted((ROOT/"data"/d).glob(f"forecast_{SEASON}_gw{gw:02d}_*.json"),reverse=True):
            j=json.loads(f.read_text(encoding="utf8"))
            if pd.Timestamp(j["generated_utc"])<pd.Timestamp(j["deadline_utc"]) and f.with_suffix(".parquet").exists(): x=pd.read_parquet(f.with_suffix(".parquet")); return x[x["round"]==gw],f"{d}/{f.name}"
    return None,None
def score():
    Q=json.loads(RULE.read_text()); live=ROOT/"data/raw/betfair/live"
    if not live.exists() or not any(live.glob("*.jsonl.gz")): print("no recordings yet"); return
    rec=recordings(live); M=pd.read_parquet(ROOT/"data/analysis/master.parquet",columns=K+["round","code","position","was_home","kickoff_time","started","goals_scored"],filters=[("season","==",SEASON)]); b=load("110_betfair_build.py")
    e=pd.DataFrame(json.loads(sorted((ROOT/"data/raw/fpl_api").glob("*/bootstrap.json"))[-1].read_text(encoding="utf8"))["elements"]); names=pd.DataFrame({"code":e.code,"full":(e.first_name+" "+e.second_name).map(b.nz),"web":e.web_name.map(b.nz)}); M=M.merge(names[["code"]],on="code"); cap=link(rec,M,names)
    if cap.empty: print("recordings, but no results yet"); return
    S=[]
    for gw,g in M[M.fixture.isin(cap.fixture.unique())].groupby("round"):
        f,src=forecast(int(gw))
        if f is None: print(f"  GW{gw}: no v3 or v4 forecast from before the deadline; its matches are left out"); continue
        s=g[(g.started==1)&(g.position!="GKP")].merge(f[["fixture","element","e_goals","xg_for_pi"]],on=["fixture","element"],how="left"); miss=s.e_goals.isna(); print(f"  GW{gw}: {src}"+(f"; starters not in it: {int(miss.sum())}, their teams are left out" if miss.any() else "")); bad=s[miss][TM].drop_duplicates(); s=s.merge(bad.assign(bad=1),on=TM,how="left"); S.append(s[s.bad.isna()].assign(gw=gw))
    if not S: return
    st=pd.concat(S).rename(columns={"xg_for_pi":"lam"}); st["y"]=(st.goals_scored>0).astype(int); z,o=bets(cap,st,Q); print(); report(z,o,"PAPER TEST"); report(*bets(cap,st,Q,"all"),"control, every starter"); print("not judged:"); report(*bets(cap,st,Q,"big"),"model edge over 9%"); report(*bets(cap,st,Q,"first"),"first rule, blended 3%+"); report(z,o[o.odds<=o.lay],"price no worse")
    a=everything(cap,st,Q); opportunities(a); a.to_parquet(B/"paper_all.parquet",index=False); print()
    if len(o): print(f"money offered at the price taken: median {o['size'].median():.0f} pounds; last price moved our way in {(o.close>o.ltp).mean():.0%}")
    n=len(o); print("verdict: "+(f"not yet ({n} bets; once, after GW38, with at least 100)" if M["round"].max()<38 or n<100 else "DUE: apply the rule in docs/BETFAIR_PLAN.md once")); o.to_parquet(B/"paper_bets.parquet",index=False)
def selftest():
    import tempfile; Q=json.loads(RULE.read_text()); G={"__file__":str(HERE/"x.py"),"__name__":"q"}; exec((HERE/"124_betfair_early.py").read_text(encoding="utf8").split("def ev(")[0].replace("Path(__file__).parent",f"Path(r'{HERE}')"),G); LAD,near=G["LAD"],G["near"]
    x=rates(["2024-25"]).rename(columns={"home":"was_home","g_pre":"e_goals","lam_pre":"lam"}); s=pd.read_parquet(B/"scorer_prices.parquet",filters=[("season","==","2024-25")]); fx=sorted(x.fixture.unique())[:60]; s=s[s.fixture.isin(fx)&s.element.notna()]; m=pd.read_parquet(B/"markets.parquet"); ko=m[(m.season=="2024-25")&(m.type=="TO_SCORE")].set_index("fixture").ko
    t=pd.read_parquet(B/"ticks.parquet",filters=[("market","in",s.market.unique().tolist())]).sort_values("min",kind="stable"); T_={k:(g["min"].to_numpy(),g.price.to_numpy()) for k,g in t.groupby(["market","sel"])}
    def at(k,u): a=T_.get(k); i=np.searchsorted(a[0],-u,side="right")-1 if a else -1; return float(a[1][i]) if i>=0 else None
    with tempfile.TemporaryDirectory() as d:
        with gzip.open(Path(d)/"2024.jsonl.gz","wt",encoding="utf8") as h:
            for f,g in s.groupby("fixture"):
                for u in list(range(70,-1,-1)):
                    ru=[]
                    for r in g.itertuples():
                        p=at((r.market,r.sel),u); i=None if p is None else int(near([p])[0]); ru.append({"id":r.sel,"name":r.name,"status":"ACTIVE","ltp":p,"back":[] if p is None else [[float(LAD[max(i-2,0)]),50.]],"lay":[] if p is None else [[float(LAD[min(i+2,len(LAD)-1)]),50.]]})
                    h.write(json.dumps({"type":"TO_SCORE","inplay":False,"status":"OPEN","event":f"F{f}","ko":ko[f].strftime("%Y-%m-%dT%H:%M:%S.000Z"),"min_to_ko":float(u),"runners":ru})+"\n")
        rec=recordings(d); M=pd.read_parquet(ROOT/"data/analysis/master.parquet",columns=K+["round","code","kickoff_time","position"],filters=[("season","==","2024-25")]); b=load("110_betfair_build.py"); S_=b.squads(); names=S_[["code","full","web"]].drop_duplicates("code"); cap=link(rec,M,names)
    tr=s.drop_duplicates(["fixture","sel"])[["fixture","sel","element"]]; ck=cap[["fixture","sel","element"]].drop_duplicates().merge(tr,on=["fixture","sel"],suffixes=("","_t")); print(f"players linked {len(ck)}, of {len(tr)}; wrong {(ck.element!=ck.element_t).sum()}")
    st=x[x.fixture.isin(fx)].copy(); st["y"]=(st.goals_scored>0).astype(int); z,o=bets(cap,st,Q); report(z,o,"replay"); [report(*bets(cap,st,Q,k),"replay, "+k) for k in ("all","big","first")]
    n=0; mis=0                       # direct calculation, one starter at a time
    sel=s.set_index(["fixture","element"])
    for (f,h_),g in st.groupby(["fixture","was_home"]):
        zz=np.log(g.lam.iloc[0]/g.e_goals.sum())
        for r in g.itertuples():
            if (f,r.element) not in sel.index: continue
            k=(sel.at[(f,r.element),"market"],sel.at[(f,r.element),"sel"]); p=at(k,55)
            if p is None or p<2.5: continue
            e=r.e_goals*np.exp(Q["S_weight"]*(zz-Q["S_centre"])); pm=1-np.exp(-e); L=LAD[min(int(near([p])[0])+2,len(LAD)-1)]
            if .03<=(1-pm)/(L-1)*.98-pm<.09:
                n+=1; q=o[(o.fixture==f)&(o.element==r.element)]; L2=LAD[min(int(near([at(k,54)])[0])+2,len(LAD)-1)]; mis+=int(len(q)!=1 or abs(q.odds.iloc[0]-L2)>1e-9)
    print(f"direct calculation {n} bets, script {len(o)}, differing {mis}"); assert n==len(o) and mis==0 and (ck.element==ck.element_t).all()
    a=everything(cap,st,Q); k=["fixture","element"]; v=a[a.starter&(a.time==55)&(a.side=="lay")&(a.ltp>=Q["min_odds"])&(a.edge>=Q["edge"][0])&(a.edge<Q["edge"][1])&a.odds.notna()&a.close.notna()].merge(o[k+["odds","clv"]],on=k,how="outer",suffixes=("","_o")); assert len(v)==len(o) and np.allclose(v.odds,v.odds_o) and np.allclose(v.clv,v.clv_o); print(f"every rule bet found in the full log with the same price and value: {len(v)}")
    b=a[a.starter&(a.side=="back")&a.odds.notna()].sample(300,random_state=1); bad=0                                      # backs, one at a time
    for r in b.itertuples(): key=(sel.at[(r.fixture,r.element),"market"],sel.at[(r.fixture,r.element),"sel"]); od=LAD[max(int(near([at(key,r.time-1)])[0])-2,0)]; dc=LAD[max(int(near([at(key,r.time)])[0])-2,0)] if at(key,r.time) else np.nan; bad+=int(abs(od-r.odds)>1e-9 or abs((r.y*(od-1)*.98-(1-r.y))-r.net)>1e-9 or (dc==dc and abs(r.p*(dc-1)*.98-(1-r.p)-r.edge)>1e-9))
    print(f"backs checked one at a time: 300, differing {bad}"); assert bad==0; opportunities(a); print("SELFTEST PASSED")
if __name__=="__main__": {"fit":fit_rule,"selftest":selftest,"score":score}[sys.argv[1] if len(sys.argv)>1 else "score"]()
