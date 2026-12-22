"""FBref per-match defensive counts (JaseZiv/worldfootballR_data, 2017-18 on) matched to FPL appearances and checked. -> data/research/dc_fbref.parquet. Run with -I."""
import sys,re,unicodedata; sys.path.insert(0,r"C:\xfpl\xFPL\analysis\research")
import lib_player as L, numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment; from difflib import SequenceMatcher; from functools import lru_cache
W=L.ROOT/"data/raw/worldfootballr"; rd=lambda k,c:pd.read_csv(W/f"ENG_M_1st_{k}_player_advanced_match_stats.csv",usecols=c,low_memory=False)
B=["Game_URL","Match_Date","Home_Team","Away_Team","Home_Away","Player","Player_Href","Min","Season_End_Year"]
D=rd("defense",B+["Tkl_Tackles","TklW_Tackles","Sh_Blocks","Blocks_Blocks","Int","Clr"]).drop_duplicates(["Game_URL","Player_Href"]); M=rd("misc",["Game_URL","Player_Href","Recov"]).drop_duplicates(["Game_URL","Player_Href"])
x=D.merge(M,on=["Game_URL","Player_Href"],how="left"); x["season"]=(x.Season_End_Year-1).astype(str)+"-"+(x.Season_End_Year%100).astype(str).str.zfill(2); x=x[x.Min>0]; assert x.season.max()<="2025-26"
def nz(s):
    s=str(s).translate(str.maketrans({"ø":"o","Ø":"O","ł":"l","Ł":"L","đ":"d","ð":"d","ß":"ss","æ":"ae","ı":"i","þ":"th"})); return re.sub(r"[^a-z ]"," ",unicodedata.normalize("NFKD",s).encode("ascii","ignore").decode().lower().replace("_"," ").replace("-"," ")).strip()
T={"manchester united":"man utd","manchester utd":"man utd","manchester city":"man city","tottenham":"spurs","tottenham hotspur":"spurs","newcastle united":"newcastle","newcastle utd":"newcastle","nottingham forest":"nott m forest","nott ham forest":"nott m forest","wolverhampton wanderers":"wolves","west ham united":"west ham","west bromwich albion":"west brom","sheffield united":"sheffield utd","brighton hove albion":"brighton","brighton and hove albion":"brighton","leicester city":"leicester","leeds united":"leeds","norwich city":"norwich","cardiff city":"cardiff","huddersfield town":"huddersfield","swansea city":"swansea","stoke city":"stoke","ipswich town":"ipswich","luton town":"luton","afc bournemouth":"bournemouth"}
tm=lambda s:T.get(re.sub(" +"," ",nz(s)),re.sub(" +"," ",nz(s)))
x["ht"],x["at"]=x.Home_Team.map(tm),x.Away_Team.map(tm)
te=pd.read_csv(L.ROOT/"data/crosswalk/team_crosswalk.csv"); te=te[te.season<="2025-26"]; tn={(s,i):tm(n) for s,i,n in zip(te.season,te.fpl_team_id,te.us_team)}
p=pd.read_parquet(L.S/"fpl_pm.parquet",columns=L.KEY+["code","name","position","team_id","opponent_team","was_home","minutes","round","kickoff_time","clearances_blocks_interceptions","tackles","recoveries"]); p=p[(p.season>="2017-18")&(p.minutes>0)].drop_duplicates(L.KEY).copy()
p["was_home"]=p.was_home.astype(str).str.lower().isin(["true","1","1.0"]); a=[tn.get((s,t)) for s,t in zip(p.season,p.team_id)]; b=[tn.get((s,t)) for s,t in zip(p.season,p.opponent_team)]
p["ht"]=np.where(p.was_home,a,b); p["at"]=np.where(p.was_home,b,a)
print("team names unmatched:",sorted(set(x.ht)-set(p.ht.dropna())),"| missing FPL names",p.ht.isna().mean())
@lru_cache(None)
def sim(u,v):
    A,C=set(u.split()),set(v.split()); return .6*len(A&C)/max(1,min(len(A),len(C)))+.4*SequenceMatcher(None,u,v).ratio()
x["nm"],p["nm"]=x.Player.map(nz),p.name.map(lambda s:re.sub(r" \d+$","",nz(re.sub(r"_\d+$","",str(s)))))
x["home"]=x.Home_Away=="Home"; G={k:g for k,g in p.groupby(["season","ht","at","was_home"])}; out=[]; miss=0
for k,g in x.groupby(["season","ht","at","home"]):
    q=G.get(k)
    if q is None: miss+=1; continue
    S=np.array([[sim(u,v) for v in q.nm] for u in g.nm]); Z=np.exp(-np.abs(g.Min.to_numpy(float)[:,None]-q.minutes.to_numpy(float)[None])/5); i,j=linear_sum_assignment(-(S+.5*Z))
    o=g.iloc[i][["Player","Player_Href","Min","Tkl_Tackles","TklW_Tackles","Sh_Blocks","Blocks_Blocks","Int","Clr","Recov"]].reset_index(drop=True); r=q.iloc[j].reset_index(drop=True); o["s"]=S[i,j]; out.append(pd.concat([r,o],axis=1))
o=pd.concat(out,ignore_index=True)
# one FBref player = one FPL code: majority vote over his matches; keep agreeing rows only
v=o.assign(w=o.s+.05).groupby(["Player_Href","code"]).w.sum().reset_index().sort_values("w").drop_duplicates("Player_Href",keep="last").set_index("Player_Href").code
o["ok"]=(o.Player_Href.map(v)==o.code)&((o.Min-o.minutes).abs()<=10); n=p.groupby("season").size()
print("team-matches without FPL side",miss); print("FPL appearances matched:",(o[o.ok].groupby("season").size()/n).round(4).to_dict()); print("weak-name kept pairs:",o[o.ok&(o.s<.35)][["Player","name"]].drop_duplicates().head(25).values.tolist())
o["cbi"]=o.Int+o.Clr+o.Sh_Blocks; o["cbi_all"]=o.Int+o.Clr+o.Blocks_Blocks
o[o.ok].drop(columns=["ht","at","nm"]).to_parquet(L.R/"dc_fbref.parquet")
def cmp(z,F,tag):
    print("\n==",tag,len(z))
    for u,w in (("cbi",F[0]),("cbi_all",F[0]),("Tkl_Tackles",F[1]),("TklW_Tackles",F[1]),("Recov",F[2])): q=z[[u,w]].dropna(); print(f"  {u:13s} mean {q[u].mean():.3f} vs {q[w].mean():.3f} exact {(q[u]==q[w]).mean():.3f} corr {np.corrcoef(q[u],q[w])[0,1]:.4f}")
    for P in ("DEF","MID","FWD"):
        w=z[(z.position==P)].dropna(subset=["cbi","Tkl_Tackles","Recov",*F]); t=10 if P=="DEF" else 12; r=P!="DEF"; f=w[F[0]]+w[F[1]]+r*w[F[2]]; h=w.cbi+w.Tkl_Tackles+r*w.Recov; print("  ",P,"hit rate trusted",round((f>=t).mean(),4),"fbref",round((h>=t).mean(),4),"same",round(((f>=t)==(h>=t)).mean(),4),"mean",round(f.mean(),2),round(h.mean(),2))
z=o[o.ok&(o.position!="GKP")]; N=["clearances_blocks_interceptions","tackles","recoveries"]
for s in ("2017-18","2018-19","2025-26"): cmp(z[(z.season==s)&z.tackles.notna()],N,s+" vs FPL")
c=pd.read_parquet(L.R/"dc_join_2024-25.parquet"); c=c[c.ok][L.KEY+["cbi_ci","t_all","rec"]]; cmp(z.merge(c,on=L.KEY),["cbi_ci","t_all","rec"],"2024-25 vs Core-Insights")
z=z.assign(y=z.cbi+z.Tkl_Tackles+(z.position!="DEF")*z.Recov); z=z[z.Min>=60]; z["hit"]=z.y>=np.where(z.position=="DEF",10,12); print("\n60+ minutes, FBref counts:"); print(z.dropna(subset=["y"]).groupby(["season","position"]).agg(y=("y","mean"),hit=("hit","mean")).unstack().round(3).to_string())
