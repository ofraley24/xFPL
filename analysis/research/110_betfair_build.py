"""RESEARCH. Betfair historic files (Basic tier: last traded price, one-minute steps) -> tidy Premier League tables with FPL ids. About 1 minute.
In : data/raw/betfair/historic/*.tar      Out: data/research/betfair/{markets,ticks,players,scorer_prices,match_prices}.parquet
Pre-match prices only. Compares nothing with the model. Columns and checks: docs/BETFAIR_DATA.md"""
import sys,json,bz2,re,glob,tarfile,unicodedata,datetime as D; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import numpy as np, pandas as pd, lib_team as T; from collections import Counter; from difflib import SequenceMatcher
ROOT=T.ROOT; RAW=ROOT/"data/raw/betfair/historic"; OUT=T.R/"betfair"; OUT.mkdir(parents=True,exist_ok=True)
CUTS=[90,60,45,30,15,5,0]                        # minutes before the scheduled kick-off
K=["season","fixture"]
def parse(b):
    """One market file -> last definition before in-play, minute it went in-play, settled runner status, pre-match trades."""
    d0=ip=last=None; tr=[]
    for l in bz2.decompress(b).splitlines():
        if not l: continue
        j=json.loads(l)
        for x in j.get("mc",[]):
            d=x.get("marketDefinition")
            if d:
                last=d
                if d.get("inPlay") and ip is None: ip=j["pt"]
                if ip is None: d0=d
            if ip is None: tr+=[(r["id"],j["pt"],r["ltp"]) for r in x.get("rc",[]) if "ltp" in r]
    return d0 or last,ip,{r["id"]:(r.get("name"),r["status"],r.get("sortPriority")) for r in last["runners"]},tr
def read(want=None):
    """All markets of the tar files; with `want`, only those of these Betfair event ids. Path: BASIC/year/month/day/event/market.bz2"""
    seen=set()
    for q in sorted(RAW.glob("*.tar")):
        with tarfile.open(q) as t:
            scorer=None
            for m in t:
                p=m.name.split("/")
                if not m.isfile() or p[-1] in seen or (want is not None and p[-2] not in want): continue
                r=parse(t.extractfile(m).read())
                if scorer is None: scorer=r[0]["marketType"]=="TO_SCORE"
                if want is None and not scorer: break       # first pass: the scorer file only
                seen.add(p[-1]); yield p[-1][:-4],p[-2],r
TR=str.maketrans({"ø":"o","Ø":"O","ł":"l","Ł":"L","đ":"d","Đ":"D","ð":"d","ß":"ss","æ":"ae","Æ":"Ae","ı":"i","þ":"th","Þ":"Th"})
nz=lambda s:" ".join(re.sub(r"[^a-z ]"," ",unicodedata.normalize("NFKD",str(s).translate(TR)).encode("ascii","ignore").decode().lower().replace("'","")).split())
def squads():
    m=pd.read_parquet(ROOT/"data/analysis/master.parquet",columns=K+["round","element","code","position","was_home","kickoff_time","minutes","started","goals_scored"]); m=m[m.season>="2020-21"].copy()
    m["k"]=pd.to_datetime(m.kickoff_time,utc=True).dt.tz_localize(None)
    N=[pd.read_csv(q,usecols=["code","first_name","second_name","web_name"]) for q in glob.glob(str(ROOT/"data/raw/vaastav/**/players_raw.csv"),recursive=True)]
    b=sorted(glob.glob(str(ROOT/"data/raw/fpl_api/*/bootstrap.json")))[-1]; N.append(pd.DataFrame(json.load(open(b,encoding="utf8"))["elements"])[["code","first_name","second_name","web_name"]])
    n=pd.concat(N[::-1]).drop_duplicates("code"); n["full"]=(n.first_name+" "+n.second_name).map(nz); n["web"]=n.web_name.map(nz)
    return m.merge(n[["code","full","web","web_name"]],on="code",how="left",validate="m:1")
AL={"lucas paqueta":"l paqueta","savinho":"savio","eli kroupi":"kroupi jr","rodri":"rodrigo"}       # Betfair name -> FPL web name, where nothing else matches
def sim(a,f,w):
    if a in (f,w) or AL.get(a)==w: return 2.
    A,F,W=set(a.split()),set(f.split()),{x for x in w.split() if len(x)>1}
    return .55*len(A&F)/max(len(A),1)+.35*SequenceMatcher(None,a,f).ratio()+(.35 if W and W<=A else 0)
def main():
    S=squads(); fx={k:g for k,g in S.groupby(K)}; ks=pd.DataFrame([(*k,g["round"].iloc[0],g.k.iloc[0]) for k,g in fx.items()],columns=K+["round","ko"])
    # 1. scorer markets -> fixtures: same kick-off time and at least 8 exact player names
    sc=list(read()); link={}
    for mk,ev,(d,ip,ru,tr) in sc:
        ko=pd.Timestamp(d["marketTime"]).tz_localize(None); nm={nz(v[0]) for v in ru.values()}; c=ks[(ks.ko-ko).abs()<pd.Timedelta(hours=2)]
        b=max(((len(nm&(set(fx[k].full)|set(fx[k].web))),k) for k in zip(c.season,c.fixture)),default=(0,None))
        if b[0]>=8: link[ev]=b[1]
    # 2. fixtures without a scorer market: use the team names Betfair gave in the others
    side={}; ev_name={ev:r[0]["eventName"] for _,ev,r in sc}
    E=pd.DataFrame([(*k,*ev_name[ev].split(" v ")) for ev,k in link.items()],columns=K+["home","away"])
    lost=[k for k in zip(ks.season,ks.fixture) if k not in set(link.values()) and fx[k].k.iloc[0]<pd.Timestamp(max(r[0]["marketTime"] for _,_,r in sc)).tz_localize(None)]
    if lost: print("played fixtures without a scorer market:",[(k,str(fx[k].k.iloc[0])) for k in lost])
    # 3. every market of those events
    M,TK,RU=[],[],[]
    for mk,ev,(d,ip,ru,tr) in read(set(link)):
        k=link[ev]; ko=pd.Timestamp(d["marketTime"]).tz_localize(None); t0=ko.value//10**6
        M.append((*k,d["marketType"],mk,ev,d["eventName"],ko,np.nan if ip is None else (ip-t0)/6e4,len(ru),len(tr)))
        RU+=[(mk,s,v[0],v[1],v[2]) for s,v in ru.items()]; TK+=[(mk,s,(pt-t0)/6e4,p) for s,pt,p in tr]
    M=pd.DataFrame(M,columns=K+["type","market","event_id","event","ko","inplay_min","runners","trades"]).merge(ks[K+["round"]],on=K)
    dup=M[M.duplicated(K+["type"],keep=False)]; print("duplicate markets (the one with most trades is kept):",dup[["event","type","market","trades"]].values.tolist())
    M=M.sort_values("trades",ascending=False).drop_duplicates(K+["type"]).sort_values(["ko","event","type"]).reset_index(drop=True)
    RU=pd.DataFrame(RU,columns=["market","sel","name","result","order"]); RU=RU[RU.market.isin(M.market)]; TK=pd.DataFrame(TK,columns=["market","sel","min","price"]); TK=TK[TK.market.isin(M.market)].sort_values(["market","sel","min"],kind="stable").reset_index(drop=True)
    TK["min"]=TK["min"].round(2)
    # 4. Betfair selection id -> FPL player code. The id is one per player, so matches vote together.
    P=RU.merge(M.loc[M.type=="TO_SCORE",K+["round","market"]],on="market"); P["nm"]=P.name.map(nz); vote={}; how={}
    for s,g in P.groupby("sel"):
        v=Counter(); nm=g.nm.iloc[-1]
        for k in list(zip(g.season,g.fixture))[::max(1,len(g)//6)]:
            c=fx[k]; q=np.array([sim(nm,f,w) for f,w in zip(c.full,c.web)]); o=np.sort(q)
            if o[-1]>=.75 and o[-1]-o[-2]>.05: v[c.code.to_numpy()[q.argmax()]]+=o[-1]
        if v: vote[s],how[s]=v.most_common(1)[0][0],v.most_common(1)[0][1]
    P["code"]=P.sel.map(vote); un=P[P.code.isna()]; print(f"runners {len(P)}, without an FPL player {len(un)}:",un.groupby("name").size().sort_values(ascending=False).head(25).to_dict())
    P=P.dropna(subset=["code"]).astype({"code":"int64"}).merge(S[K+["element","code","position","was_home","started","minutes","goals_scored","web_name"]],on=K+["code"],how="left")
    P["score"]=P.sel.map(how); d2=P[P.element.notna()].duplicated(K+["code"],keep=False); print("two runners for one player:",P[P.element.notna()][d2][["name","web_name"]].drop_duplicates().values.tolist()[:10])
    P=P.sort_values("score").drop_duplicates(["market","code"],keep="last")
    pl=P[["sel","name","code","web_name"]].dropna().drop_duplicates("sel",keep="last"); odd=pl[[nz(a)!=nz(b) and nz(b) not in nz(a) for a,b in zip(pl.name,pl.web_name)]]; print("matched on weaker evidence:",odd[["name","web_name"]].values.tolist()[:60])
    P=P[P.element.notna()].astype({"element":int})
    # 5. price in force at each cut, and its age in minutes
    def at(keys):
        o=keys.copy()
        for c in CUTS:
            z=TK[TK["min"]<=-c].drop_duplicates(["market","sel"],keep="last"); z=z.assign(**{f"p{c}":z.price,f"age{c}":(-c-z["min"]).round(1)}); o=o.merge(z[["market","sel",f"p{c}",f"age{c}"]],on=["market","sel"],how="left")
        return o
    sp=at(P[K+["round","element","code","position","was_home","market","sel","name","result"]]).sort_values(K+["element"]).reset_index(drop=True)
    # 6. match odds and over/under -> one row per fixture and cut, with implied team goals (method of 39_odds_team_xg)
    w=at(RU.merge(M.loc[M.type!="TO_SCORE",K+["round","market","type","event"]],on="market")); h=w.event.str.split(" v ").str
    w["o"]=np.select([w.name.eq("The Draw"),w.name.eq(h[0]),w.name.eq(h[1]),w.name.str.startswith("Over"),w.name.str.startswith("Under")],["d","h","a","over","under"],"?"); assert (w.o!="?").all(),w[w.o=="?"][["event","name"]]
    R=[]
    for c in CUTS:
        x=w.pivot(index=K+["round"],columns="o",values=f"p{c}")[["h","d","a","over","under"]]; g=w.groupby(K+["round"])[f"age{c}"].max().reindex(x.index); ok=x.notna().all(axis=1).to_numpy(); I=(1/x).to_numpy()
        L=np.full((len(x),2),np.nan); q=np.c_[I[:,:3]/I[:,:3].sum(1,keepdims=True),I[:,3:]/I[:,3:].sum(1,keepdims=True)]; L[ok]=T.implied(q[ok])
        R.append(x.reset_index().assign(cut=c,oldest_age=g.to_numpy(),sum_1x2=I[:,:3].sum(1),sum_ou=I[:,3:].sum(1),lam_h=L[:,0],lam_a=L[:,1]))
    mp=pd.concat(R).rename_axis(columns=None).sort_values(K+["cut"]).reset_index(drop=True)
    for n,d in (("markets",M),("ticks",TK),("players",pl),("scorer_prices",sp),("match_prices",mp)): d.to_parquet(OUT/f"{n}.parquet",index=False); print(n,d.shape)
    # 7. checks
    print("\nfixtures with each market\n",M.groupby(["season","type"]).fixture.nunique().unstack()); s=S[(S.started==1)&(S.position!="GKP")].merge(M.loc[M.type=="TO_SCORE",K],on=K).merge(sp[K+["element","p30","age30","p5"]],on=K+["element"],how="left",indicator=True)
    print("\noutfield starters: listed, priced at 30 and 5 min, traded in the 30 min before\n",s.assign(listed=s._merge=="both",at30=s.p30.notna(),fresh=s.age30<=30,at5=s.p5.notna()).groupby("season")[["listed","at30","fresh","at5"]].mean().round(3)); print("starters not listed:",s[s._merge!="both"].groupby("web_name").size().sort_values(ascending=False).head(12).to_dict())
    r=sp.merge(S[K+["element","goals_scored","minutes"]],on=K+["element"]); r=r[(r.minutes>0)&r.result.isin(["WINNER","LOSER"])]; bad=r[(r.result=="WINNER")!=(r.goals_scored>0)]; print(f"\nBetfair settlement against FPL goals: {len(bad)} of {len(r)} disagree",bad[K+["name","result","goals_scored"]].head(15).values.tolist())
    e=pd.read_parquet(T.R/"epl_matches.parquet",columns=K+["pre_h","pre_a","close_h","close_a"]); z=mp[mp.cut==30].merge(e.dropna(subset=["fixture"]),on=K); print("team goals at 30 min against bookmakers:",{f"{a}~{b}":(round(np.corrcoef(np.log(z[a]),np.log(z[b]))[0,1],4),round((z[a]/z[b]).mean(),3)) for a,b in (("lam_h","pre_h"),("lam_h","close_h"),("lam_a","close_a")) if z[[a,b]].notna().all().all()} or z[["lam_h","pre_h","close_h"]].isna().sum().to_dict())
    y=mp[mp.cut==30]; print("match prices at 30 min:",y[["lam_h","lam_a"]].notna().mean().round(4).to_dict(),"book sums",y[["sum_1x2","sum_ou"]].quantile([.01,.5,.99]).round(3).to_dict(),"oldest price, min",y.oldest_age.quantile([.5,.9,.99]).to_dict())
    print("went in-play, min after scheduled kick-off",M.inplay_min.quantile([0,.01,.5,.99,1]).round(1).to_dict())
if __name__=="__main__": main()
