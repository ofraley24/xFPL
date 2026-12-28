"""Coverage only: which upcoming EPL matches have US player prices, how long before kick-off."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import importlib.util as u, pandas as pd
s=u.spec_from_file_location("f80",Path(__file__).parent/"80_props_fetch.py"); P=u.module_from_spec(s); s.loader.exec_module(P)
now=pd.Timestamp.now("UTC"); tag=now.strftime("%Y%m%dT%H%M"); ev=P.get(f"/sports/{P.SP}/events",f"live/events_{tag}"); MK="player_goal_scorer_anytime,player_assists,player_shots_on_target"
print(tag,"upcoming matches",len(ev))
for e in sorted(ev,key=lambda e:e["commence_time"])[:10]:
    j=P.get(f"/sports/{P.SP}/events/{e['id']}/odds",f"live/{tag}_{e['id']}",regions="us",markets=MK,oddsFormat="decimal")
    r=pd.DataFrame([(b["key"],k["key"],o.get("description")) for b in j.get("bookmakers",[]) for k in b["markets"] for o in k["outcomes"]],columns=["b","m","p"]); g=r.groupby("m").agg(p=("p","nunique"),b=("b","nunique"))
    print(e["commence_time"],f"{(pd.Timestamp(e['commence_time'])-now).total_seconds()/3600:.0f}h",f"{e['home_team']} v {e['away_team']}"[:46],{k.replace('player_',''):f"{a} players/{b} books" for k,(a,b) in zip(g.index,g.to_numpy())} or "NONE",sorted(r.b.unique()))
print("credits left",P.left)
