"""Transfermarkt-derived CC0 dataset (dcaribou/transfermarkt-datasets): keep what concerns EPL players, drop everything from 2026-07-01 on."""
import pandas as pd; from pathlib import Path
D=Path(__file__).resolve().parents[2]/"data/raw/transfermarkt_datasets"; R=Path(__file__).resolve().parents[2]/"data/research"
g=pd.read_csv(D/"games.csv.gz",low_memory=False,parse_dates=["date"]); g=g[g.date<"2026-07-01"]
print(g.columns.tolist()); epl=g[(g.competition_id=="GB1")&(g.season>=2015)]; print(epl.groupby("season").size().to_dict())
clubs=set(epl.home_club_id); 
l=pd.concat([c for c in pd.read_csv(D/"game_lineups.csv.gz",chunksize=500000,low_memory=False)]); print(l.columns.tolist(),len(l))
pl=set(l[l.game_id.isin(epl.game_id)].player_id); print("EPL players",len(pl)); l=l[l.player_id.isin(pl)|l.club_id.isin(clubs)]
a=pd.read_csv(D/"appearances.csv.gz",low_memory=False); print(a.columns.tolist()); a=a[a.player_id.isin(pl)]
k=g[g.game_id.isin(set(l.game_id)|set(a.game_id))]; print(k[k.season>=2016].groupby(["competition_id","season"]).size().unstack().dropna(how="all").to_string())
l=l[l.game_id.isin(g.game_id)]; a=a[a.game_id.isin(g.game_id)]
g.to_parquet(R/"tm_games.parquet"); l.astype({c:str for c in l.select_dtypes("object")}).to_parquet(R/"tm_lineups.parquet"); a.to_parquet(R/"tm_apps.parquet")
for f in ("players","player_valuations","transfers"):
    x=pd.read_csv(D/f"{f}.csv.gz",low_memory=False); x=x[x.player_id.isin(pl)]; print(f,len(x),x.columns.tolist()); x.to_parquet(R/f"tm_{f}.parquet")
print(l.type.value_counts().to_dict(), l.position.value_counts().head(20).to_dict())
q=l[l.game_id.isin(epl.game_id)].merge(g[["game_id","season"]],on="game_id"); print(q.groupby(["season","type"]).size().unstack())
