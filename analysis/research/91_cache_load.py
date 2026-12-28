"""FPL snapshots of Randdalf/fplcache (public domain, four a day since April 2021) -> data/research/fplcache_<season>.parquet.
One row per snapshot and player: flags, news, ownership, transfers in the window, price, FPL's own forecast. 2026-27 is not read (held out)."""
import sys, lzma, json; from pathlib import Path; import numpy as np, pandas as pd
from joblib import Parallel, delayed
ROOT=Path(__file__).resolve().parents[2]; C=ROOT/"data/raw/fplcache/repo/cache"; R=ROOT/"data/research"
COL=["id","code","status","chance_of_playing_next_round","chance_of_playing_this_round","news","news_added","transfers_in_event","transfers_out_event","selected_by_percent","now_cost","cost_change_event","ep_next","ep_this","form","team","corners_and_indirect_freekicks_order","direct_freekicks_order","penalties_order"]
def one(f):
    t=pd.Timestamp(f"{f.parts[-4]}-{int(f.parts[-3]):02d}-{int(f.parts[-2]):02d} {f.name[:2]}:{f.name[2:4]}")
    try: b=json.loads(lzma.open(f).read())
    except Exception as e: return (str(f),repr(e)[:80])
    ev=b["events"]; nx=next((e for e in ev if e.get("is_next")),None)
    if nx is None or not b["elements"]: return (str(f),"no next gameweek")
    y=int(ev[0]["deadline_time"][:4]); x=pd.DataFrame(b["elements"]).reindex(columns=COL)
    return x.assign(season=f"{y}-{(y+1)%100:02d}",round=nx["id"],snap=t,deadline=pd.Timestamp(nx["deadline_time"]).tz_convert(None),total_players=b.get("total_players"))
if __name__=="__main__":
    s=sys.argv[1]; y=int(s[:4]); F=[f for f in C.glob("*/*/*/*.json.xz") if (int(f.parts[-4]),int(f.parts[-3]))>=(y,6) and (int(f.parts[-4]),int(f.parts[-3]))<=(y+1,5)]
    assert y<=2025; o=Parallel(8)(delayed(one)(f) for f in F); bad=[x for x in o if isinstance(x,tuple)]; x=pd.concat([x for x in o if not isinstance(x,tuple)],ignore_index=True)
    x=x[x.season==s]
    for c in ("selected_by_percent","ep_next","ep_this","form","chance_of_playing_next_round","chance_of_playing_this_round","penalties_order","corners_and_indirect_freekicks_order","direct_freekicks_order"): x[c]=pd.to_numeric(x[c],errors="coerce").astype("float32")
    for c in ("status","news","news_added"): x[c]=x[c].astype("category")
    x=x.rename(columns={"id":"element"}); x.to_parquet(R/f"fplcache_{s}.parquet",index=False)
    g=x.groupby("round").apply(lambda q:(q.deadline.iloc[0]-q.snap[q.snap<q.deadline-pd.Timedelta(minutes=90)].max()).total_seconds()/3600)
    print(s,len(F),"files",len(bad),"skipped",bad[:3],"| rounds",x["round"].nunique(),"| hours before deadline of last snapshot:",g.round(1).tolist(),flush=True)
