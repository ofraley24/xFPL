import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd
base=pd.read_parquet(L.S/"xp_pred.parquet",columns=L.KEY+["round","xp","total_points"]).rename(columns={"xp":"live"}); base=base[base.season<="2024-25"]
rows=[]
for n in sys.argv[1:]:
    r=pd.read_parquet(L.R/f"run_{n}.parquet"); x=base.merge(r[L.KEY+["xp","xp_mc","bonus","e_bonus","e_goals","e_assists","e_cs","clean_sheets","goals_scored","assists","position"]],on=L.KEY,validate="1:1")
    for c in (["live"] if not rows else [])+["xp"]+(["xp_mc"] if n in("old","v2") else []):
        m=L.metrics(x,c); b=L.boot(x,c,"live"); se=x.groupby("season").apply(lambda g:((g[c]-g.total_points)**2).mean()-((g.live-g.total_points)**2).mean())
        rows.append({"run":n if c=="xp" else c if c=="live" else n+" (raw MC)",**{k:round(v,4) for k,v in m.items()},"dMSE":round(b[0],4),"lo":round(b[1],4),"hi":round(b[2],4),"seasons better":int((se<0).sum())})
print(pd.DataFrame(rows).to_string(index=False))
