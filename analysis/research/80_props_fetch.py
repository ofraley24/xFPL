"""The Odds API, historical EPL player prices. Never prints the key. Every response is cached, so nothing is paid for twice.
80_props_fetch.py check | pilot | full <markets> <season,...>     2026-27 is refused."""
import sys,json,time,urllib.request,urllib.parse,urllib.error; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, lib_team as T, pandas as pd
D=L.ROOT/"data/raw/odds_api"; D.mkdir(parents=True,exist_ok=True); B="https://api.the-odds-api.com/v4"; SP="soccer_epl"; FLOOR=300
KEY=next((l.split("=",1)[1].strip().strip("'\"") for l in (L.ROOT/".env").read_text(encoding="utf-8-sig").splitlines() if l.strip().startswith(("ODDS_API_KEY=","ODDS_API="))),None)
assert KEY,"ODDS_API_KEY not found in .env"
left=None
def get(path,name,**q):
    global left; f=D/f"{name}.json"
    if f.exists(): return json.loads(f.read_text(encoding="utf8"))
    if left is not None and left<FLOOR: raise SystemExit(f"stopping: {left} credits left")
    for k in range(5):
        try:
            with urllib.request.urlopen(f"{B}{path}?"+urllib.parse.urlencode({**q,"apiKey":KEY}),timeout=60) as r: left=int(float(r.headers.get("x-requests-remaining",0))); j=json.loads(r.read()); break
        except urllib.error.HTTPError as e:
            m=e.read().decode("utf8","ignore").replace(KEY,"***")[:300]
            if e.code==429: time.sleep(2+3*k); continue
            if e.code in (404,422): j={"error":m}; break
            raise SystemExit(f"HTTP {e.code} {m}") from None
        except (urllib.error.URLError,TimeoutError): time.sleep(3)
    else: raise SystemExit("no answer after 5 tries")
    f.parent.mkdir(parents=True,exist_ok=True); f.write_text(json.dumps(j),encoding="utf8"); return j
iso=lambda t:pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%SZ")
def fixtures(seasons):
    assert max(seasons)<="2025-26"; m=T.matches(); m=m[m.season.isin(seasons)&m.fixture.notna()].copy(); m["round"]=m["round"].astype(int); m["fixture"]=m.fixture.astype(int); return m[["season","round","fixture","deadline","t","home_team","away_team"]]
W=lambda s:s.lower().replace(" and "," ").replace("&"," ").split()
def event(m,at,tag):
    ev=get(f"/historical/sports/{SP}/events",f"events/{tag}",date=iso(at)).get("data",[]); 
    c=[e for e in ev if abs((pd.Timestamp(e["commence_time"]).tz_localize(None)-m.t).total_seconds())<36*3600 and W(e["home_team"])[0]==W(m.home_team)[0] and W(e["away_team"])[0]==W(m.away_team)[0]]
    if len(c)>1: c=[e for e in c if set(W(e["home_team"]))&set(W(m.home_team))==set(W(m.home_team))&set(W(e["home_team"])) and W(e["home_team"])[:2]==W(m.home_team)[:2]]or c
    return c[0] if len(c)==1 else None
def odds(m,h,markets):
    at=m.deadline-pd.Timedelta(hours=h); e=event(m,at,f"{m.season}_{m.round:02d}_{h}")
    return None if e is None else get(f"/historical/sports/{SP}/events/{e['id']}/odds",f"odds/{m.season}_{m.fixture:03d}_{h}_{'-'.join(markets)}",date=iso(at),regions="us",markets=",".join(markets),oddsFormat="decimal")
def table(j):
    d=(j or {}).get("data") or {}; return [(b["key"],k["key"],o.get("description"),o["name"],o["price"],o.get("point")) for b in d.get("bookmakers",[]) for k in b["markets"] for o in k["outcomes"]]
if __name__=="__main__":
    c=sys.argv[1]
    if c=="check":
        s=get("/sports","sports"); print("EPL active:",[x["active"] for x in s if x["key"]==SP],"credits left",left)
    elif c=="pilot":
        x=fixtures(["2023-24","2024-25","2025-26"]); x=x[x["round"].isin([4,13,22,33])]; x=x.groupby(["season","round"]).sample(2,random_state=1)
        MK=["player_goal_scorer_anytime","player_assists","player_shots_on_target"]
        for m in x.itertuples():
            for h in ((24,2) if m.round in (13,33) else (24,)):
                r=pd.DataFrame(table(odds(m,h,MK)),columns=["book","mkt","player","side","price","pt"]); g=r.groupby("mkt").agg(p=("player","nunique"),b=("book","nunique")); print(m.season,m.round,f"{m.home_team} v {m.away_team}"[:42],f"T-{h}h, {(m.t-m.deadline).total_seconds()/3600+h:.0f}h to kick-off",{k.replace('player_',''):tuple(v) for k,v in zip(g.index,g.to_numpy())} or "NONE")
        print("credits left",left)
    else:
        from concurrent.futures import ThreadPoolExecutor
        x=[m for m in fixtures(sys.argv[3].split(",")).itertuples() if m.season>"2023-24" or m.round>=36]; MK=sys.argv[2].split(","); h=int(sys.argv[4]) if len(sys.argv)>4 else 24
        for m in {(m.season,m.round):m for m in x}.values(): event(m,m.deadline-pd.Timedelta(hours=h),f"{m.season}_{m.round:02d}_{h}")
        with ThreadPoolExecutor(8) as ex: r=list(ex.map(lambda m:odds(m,h,MK),x))
        print("matches",len(x),"no event",sum(v is None for v in r),"with prices",sum(bool(table(v)) for v in r),"credits left",left)
