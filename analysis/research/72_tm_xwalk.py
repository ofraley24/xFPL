"""Transfermarkt ids -> FPL ids. Clubs and fixtures by date and score; players by their minutes in shared fixtures, names as a tie-break."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, lib_team as T, numpy as np, pandas as pd, unicodedata, re
from difflib import SequenceMatcher
R=L.R; m=T.matches(); m=m[m.fixture.notna()].copy(); m["d"]=m.t.dt.normalize()
g=pd.read_parquet(R/"tm_games.parquet"); g=g[(g.competition_id=="GB1")&g.season.between(2016,2025)].copy()
g["ss"]=[f"{y}-{(y+1)%100:02d}" for y in g.season]
v=g.merge(m,left_on=["ss","date","home_club_goals","away_club_goals"],right_on=["season","d","home_goals","away_goals"])
c=pd.concat([v[["home_club_id","home_team"]].set_axis(["id","t"],axis=1),v[["away_club_id","away_team"]].set_axis(["id","t"],axis=1)])
c=c.groupby(["id","t"]).size().reset_index(name="n").sort_values("n").drop_duplicates("id",keep="last"); assert c.t.is_unique; cm=c.set_index("id").t
g["home_team"],g["away_team"]=g.home_club_id.map(cm),g.away_club_id.map(cm)
fx=m[["season","fixture","home_team","away_team","d","deadline"]].merge(g[["ss","home_team","away_team","game_id","home_club_id","away_club_id","date"]],left_on=["season","home_team","away_team"],right_on=["ss","home_team","away_team"],how="left",validate="1:1")
print("fixtures",len(fx),"unmatched",fx.game_id.isna().sum(),"date off by >1 day",((fx.date-fx.d).dt.days.abs()>1).sum())
fx["fixture"]=fx.fixture.astype(int); fx.drop(columns="ss").to_parquet(R/"tm_fixture_xw.parquet",index=False)
d=L.master("2025-26")[["season","fixture","element","code","was_home","minutes","started","position"]].merge(fx[["season","fixture","game_id","home_club_id","away_club_id"]],on=["season","fixture"])
d["club"]=np.where(d.was_home.astype(bool),d.home_club_id,d.away_club_id)
l=pd.read_parquet(R/"tm_lineups.parquet",columns=["game_id","player_id","club_id","type","position","player_name"]); l=l[l.game_id.isin(fx.game_id)].drop_duplicates(["game_id","player_id"])
a=pd.read_parquet(R/"tm_apps.parquet",columns=["game_id","player_id","minutes_played"]).drop_duplicates(["game_id","player_id"])
l=l.merge(a,on=["game_id","player_id"],how="left"); l["st"]=(l.type=="starting_lineup").astype(int); l["mp"]=l.minutes_played.fillna(0)
j=d[d.minutes>0].merge(l[(l.mp>0)|(l.st==1)],left_on=["game_id","club"],right_on=["game_id","club_id"],suffixes=("","_tm"))
j["ok"]=(j.started==j.st)&((j.minutes-j.mp).abs()<=6)
s=j.groupby(["code","player_id"]).agg(n=("ok","size"),ok=("ok","sum"),nm=("player_name","first")).reset_index()
names=[]
import glob
for f in glob.glob(str(L.ROOT/"data/raw/vaastav/**/players_raw.csv"),recursive=True)+glob.glob(str(L.ROOT/"data/raw/vaastav/**/*players*.csv"),recursive=True):
    try: x=pd.read_csv(f,encoding="utf8",low_memory=False)
    except Exception: continue
    if {"code","first_name","second_name","web_name"}<=set(x): names.append(x[["code","first_name","second_name","web_name"]])
try: 
    import json
    pp=pd.read_csv(L.ROOT/"data/fpl/fpl_players.csv",low_memory=False); 
    if {"code","first_name","second_name","web_name"}<=set(pp): names.append(pp[["code","first_name","second_name","web_name"]])
except Exception as e: print(e)
nm=pd.concat(names).drop_duplicates("code").set_index("code") if names else pd.DataFrame(columns=["first_name","second_name","web_name"]); print("FPL names",len(nm),"codes",d.code.nunique(), "without name",(~pd.Index(d.code.unique()).isin(nm.index)).sum())
N=lambda s:re.sub("[^a-z ]","",unicodedata.normalize("NFKD",str(s).replace("ø","o").replace("ł","l").replace("đ","d")).encode("ascii","ignore").decode().lower())
def sim(code,t):
    if code not in nm.index: return 0
    f,s_,w=nm.loc[code]; t=N(t); fu=N(f"{f} {s_}"); tw=set(t.split()); 
    return max(SequenceMatcher(None,fu,t).ratio(),SequenceMatcher(None,N(w),t).ratio(),SequenceMatcher(None,N(w),t.split()[-1] if t else "").ratio(),len(tw&set(fu.split()))/max(len(tw),1))
napp=d[d.minutes>0].groupby("code").size(); s["na"]=s.code.map(napp); s["share"]=s.ok/s.na
s["sim"]=[sim(c_,t) for c_,t in zip(s.code,s.nm)]
s["sc"]=s.share+s.sim+.02*np.log1p(s.ok); s=s[(s.ok>0)&((s.sim>.55)|((s.share>.8)&(s.ok>=5)))]
s=s.sort_values("sc",ascending=False); x=[];uc,ut=set(),set()
for r in s.itertuples():
    if r.code in uc or r.player_id in ut: continue
    uc.add(r.code);ut.add(r.player_id);x.append(r)
x=pd.DataFrame(x); q=pd.Series(napp); un=q[~q.index.isin(x.code)]
print("codes with appearances",len(q),"matched",len(x),"appearances unmatched share",round(un.sum()/q.sum(),4)); print(x[(x.share<.7)|(x.sim<.6)][["code","nm","na","ok","share","sim"]].head(25).to_string()); print(x.share.describe().round(3).to_dict())
# players without FPL appearances: bench listings only, matched by name within the club
rest=d[~d.code.isin(uc)][["code","club"]].drop_duplicates(); tl=l[~l.player_id.isin(ut)][["player_id","club_id","player_name"]].drop_duplicates(["player_id","club_id"])
y=rest.merge(tl,left_on="club",right_on="club_id"); y["sim"]=[sim(a_,b_) for a_,b_ in zip(y.code,y.player_name)]; y=y[y.sim>=.85].sort_values("sim",ascending=False).drop_duplicates("code").drop_duplicates("player_id"); print("by name only",len(y))
pd.concat([x[["code","player_id","sim","share"]],y[["code","player_id","sim"]]]).to_parquet(R/"tm_player_xw.parquet",index=False)
w=d[d.minutes>0].merge(pd.read_parquet(R/"tm_player_xw.parquet"),on="code").merge(l[["game_id","player_id","st","mp"]],on=["game_id","player_id"],how="left")
print("start agreement",(w.st==w.started).groupby(w.season).mean().round(4).to_dict())
