"""Player prices -> FPL ids (only the two squads in the match are candidates) and fair-ish probabilities. 82_props_match.py -> data/research/props.parquet"""
import sys,json,re,glob,unicodedata; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import importlib.util as u, lib_player as L, numpy as np, pandas as pd; from difflib import SequenceMatcher; from functools import lru_cache
sp=u.spec_from_file_location("f80",Path(__file__).parent/"80_props_fetch.py"); P=u.module_from_spec(sp); sp.loader.exec_module(P)
TR=str.maketrans({"ø":"o","Ø":"O","ł":"l","Ł":"L","đ":"d","Đ":"D","ð":"d","ß":"ss","æ":"ae","Æ":"Ae","ı":"i","þ":"th","Þ":"Th"})
nz=lambda s:" ".join(re.sub(r"[^a-z ]"," ",unicodedata.normalize("NFKD",str(s).translate(TR)).encode("ascii","ignore").decode().lower().replace("'","")).split())
R=[]
for m in P.fixtures(["2023-24","2024-25","2025-26"]).itertuples():
    f=P.D/f"odds/{m.season}_{m.fixture:03d}_24_player_goal_scorer_anytime-player_assists.json"
    if f.exists():
        for b,k,p,side,pr,pt in P.table(json.loads(f.read_text(encoding="utf8"))):
            if p and pr and pr>1 and ((k=="player_goal_scorer_anytime" and side=="Yes") or (k=="player_assists" and side=="Over" and pt==.5)): R.append((m.season,m.round,m.fixture,b,"g" if "goal" in k else "a",p,1/pr))
r=pd.DataFrame(R,columns=["season","round","fixture","book","mkt","player","ip"]); r["nm"]=r.player.map(nz); r=r[~r.nm.str.contains("no goal|own goal|no scorer")]
N=[]
for q in glob.glob(str(L.ROOT/"data/raw/vaastav/**/players_raw.csv"),recursive=True):
    x=pd.read_csv(q,usecols=lambda c:c in("code","first_name","second_name","web_name"),low_memory=False); N.append(x)
n=pd.concat(N).drop_duplicates("code"); d=L.master("2025-26")[L.KEY+["code","universe","minutes"]]; d=d[d.season>="2023-24"].merge(n,on="code",how="left"); print("codes without a name",d.first_name.isna().mean().round(4)); d=d[d.first_name.notna()]
d["full"]=(d.first_name+" "+d.second_name).map(nz); d["web"]=d.web_name.map(lambda s:nz(re.sub(r"^[A-Z]\.",""  ,str(s))))
AL={"lucas paqueta":"paqueta","carlos casemiro":"casemiro","eli junior kroupi":"kroupi jr","fernando lopez gonzalez":"fer lopez","yeremi pino":"yeremy","rodri":"rodrigo","toluwalase emmanuel arokodare":"tolu"}   # listing -> FPL web name
@lru_cache(None)
def sim(a,f,w):
    if w and AL.get(a,a) in (w,w.split()[-1]): return 1.5
    A,F,Wb=set(a.split()),set(f.split()),set(w.split()); t=len(A&F)/max(len(A),1); s=SequenceMatcher(None,a,f).ratio(); wb=.35 if Wb and Wb<=A else 0; return .55*t+.35*s+wb
out=[]
for k,g in r.drop_duplicates(["season","fixture","nm"]).groupby(["season","fixture"]):
    c=d[(d.season==k[0])&(d.fixture==k[1])]; S=np.array([[sim(a,f,w) for f,w in zip(c.full,c.web)] for a in g.nm]); j=S.argmax(1); s2=np.sort(S,1)[:,-2]
    out.append(pd.DataFrame({"season":k[0],"fixture":k[1],"nm":g.nm.to_numpy(),"code":c.code.to_numpy()[j],"element":c.element.to_numpy()[j],"full":c.full.to_numpy()[j],"s":S.max(1),"gap":S.max(1)-s2}))
o=pd.concat(out); ok=(o.s>=.75)&~o.nm.isin(["thiago silva"])&(o.gap>.05); v=o[ok].groupby(["nm","code"]).s.sum().reset_index().sort_values("s").drop_duplicates("nm",keep="last").set_index("nm").code
o=o[ok&(o.nm.map(v)==o.code)]; o=o.sort_values("s").drop_duplicates(["season","fixture","element"],keep="last")
un=r[~r.nm.isin(o.nm)].drop_duplicates(["season","fixture","nm"]).groupby("nm").size().sort_values(ascending=False); print("unmatched listings",un.sum(),"of",len(r.drop_duplicates(["season","fixture","nm"])),un.head(25).to_dict())
w=o[o.s<1.0].drop_duplicates("nm")[["nm","full","s"]]; print("one-name players:",o[o.s==1.5].drop_duplicates("nm")[["nm","full"]].values.tolist()); print("weakest accepted",w.sort_values("s").head(25).values.tolist())
r=r.merge(o[["season","fixture","nm","element"]],on=["season","fixture","nm"]).drop_duplicates(["season","fixture","book","mkt","element"]); r.drop(columns="nm").to_parquet(L.R/"props_books.parquet",index=False)
# books differ in margin and in who they list: put each book on a common scale with a per-market additive log effect, then average
r["lr"]=np.log(-np.log1p(-r.ip.clip(upper=.95)))      # implied Poisson rate, margin included
z=r.copy(); z["pm"]=z.lr-z.groupby(["season","fixture","mkt","element"]).lr.transform("mean"); print("book effects",z.groupby(["mkt","book"]).pm.agg(["mean","size"]).round(3).to_dict("index")); 
b=z.groupby(["mkt","book"]).pm.mean(); r["lr"]-=[b[k] for k in zip(r.mkt,r.book)]
p=r.groupby(["season","round","fixture","element","mkt"]).agg(lr=("lr","mean"),nb=("book","size")).unstack("mkt"); p.columns=[f"{a}_{m}" for a,m in p.columns]; p=p.reset_index(); p.to_parquet(L.R/"props.parquet",index=False)
q=d.merge(p,on=L.KEY,how="left"); q=q.merge(L.master('2025-26')[L.KEY+['position']],on=L.KEY); q=q[(q.position!='GKP')&q.fixture.isin(p.fixture)]; print(len(p),"player-matches; starters outside goal priced:",q[q.minutes>=60].groupby("season").lr_g.apply(lambda s:s.notna().mean()).round(3).to_dict())
