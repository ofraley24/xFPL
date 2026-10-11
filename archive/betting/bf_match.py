import pandas as pd, numpy as np
ALIAS = {"Athletic Club":"Athletic Bilbao","Bayer Leverkusen":"Leverkusen","Borussia Dortmund":"Dortmund",
 "Borussia M.Gladbach":"Mgladbach","Darmstadt":"SV Darmstadt","FC Cologne":"FC Koln","Fortuna Duesseldorf":"Fortuna Dusseldorf",
 "Greuther Fuerth":"Greuther Furth","Hannover 96":"Hannover","Mainz 05":"Mainz","Manchester City":"Man City",
 "Manchester United":"Man Utd","Newcastle United":"Newcastle","Nottingham Forest":"Nottm Forest","Nuernberg":"Nurnberg",
 "RasenBallsport Leipzig":"RB Leipzig","Real Betis":"Betis","Real Oviedo":"Oviedo","Real Valladolid":"Valladolid",
 "SD Huesca":"Huesca","Sheffield United":"Sheff Utd","St. Pauli":"St Pauli","VfB Stuttgart":"Stuttgart",
 "West Bromwich Albion":"West Brom","Wolverhampton Wanderers":"Wolves","Real Sociedad":"Sociedad"}
b = pd.read_csv("/mnt/user-data/uploads/Downloads/bf_1x2_market_summary.csv", low_memory=False)
b["kick"] = pd.to_datetime(b.market_time, errors="coerce").dt.tz_localize(None)
b = b[(b.kick>="2014-07-01")&(b.kick<"2026-10-01")&b.country.isin(["GB","DE","ES"])].copy()
for c in ["ltp_t45_home","ltp_t45_draw","ltp_t45_away","ltp_close_home","ltp_close_draw","ltp_close_away","tv_home","tv_draw","tv_away"]:
    b[c]=pd.to_numeric(b[c],errors="coerce")
b["d"]=b.kick.dt.normalize()
m = pd.read_pickle("matches.pkl"); m=m[m.league.isin(["EPL","La_liga","Bundesliga"])].copy()
m["uh"]=m.home_team.map(lambda x: ALIAS.get(x,x)); m["ua"]=m.away_team.map(lambda x: ALIAS.get(x,x))
m["d"]=pd.to_datetime(m.date).dt.normalize()
rows=[]
for k in (0,-1,1):
    mm=m.copy(); mm["dj"]=mm.d+pd.Timedelta(days=k)
    j=mm.merge(b, left_on=["dj","uh","ua"], right_on=["d","home_name","away_name"], suffixes=("","_b"))
    j["dday"]=k; rows.append(j)
j=pd.concat(rows).sort_values("n_updates",ascending=False)
# one market per match (most-updated), one match per market
j=j.drop_duplicates("match_id").drop_duplicates("market_id")
print("matches (3 leagues):",len(m),"matched:",len(j))
m["season"]=m.season.astype(int); j["season"]=j.season.astype(int)
print(j.groupby(["league","season"]).size().unstack(0))
print("dday dist:", j.dday.value_counts().to_dict())
# kickoff time sanity: understat local vs betfair UTC
j["kdiff_h"]=((pd.to_datetime(j.date)-j.kick).dt.total_seconds()/3600)
print(j.kdiff_h.describe())
j.to_pickle("bf_matched.pkl")
