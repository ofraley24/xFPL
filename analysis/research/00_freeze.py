#!/usr/bin/env python3
"""Freeze the research inputs with 2026-27 REMOVED (data/research/snap). Every research script reads only this folder,
so no experiment can see a 2026-27 row, and the live pipeline can keep rewriting its own files meanwhile."""
import json
from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
D, S = ROOT / "data", ROOT / "data" / "research" / "snap"
CUT = pd.Timestamp("2026-07-01")
S.mkdir(parents=True, exist_ok=True)
log = {}


def put(df, name):
    if "season" in df and df.season.dtype == object:
        assert df.season.max() <= "2025-26", name
    df.to_parquet(S / f"{name}.parquet", index=False)
    log[name] = [len(df), str(df.season.max()) if "season" in df else ""]


def seasoned(df):
    return df[df.season <= "2025-26"].reset_index(drop=True)


put(seasoned(pd.read_parquet(D / "analysis/master.parquet")), "master")
put(seasoned(pd.read_parquet(D / "analysis/scorer_assist_dataset.parquet")), "scorer")
m = pd.read_csv(D / "interim/merged/model_v1/matches_unified.csv", parse_dates=["date"])
put(m[m.date < CUT].reset_index(drop=True), "matches")
put(seasoned(pd.read_csv(D / "ratings_eval/fpl_team_fixture_ratings.csv")), "ratings")
put(seasoned(pd.read_csv(D / "crosswalk/fixture_crosswalk.csv")), "fixture_xw")
put(seasoned(pd.read_csv(D / "crosswalk/team_crosswalk.csv")), "team_xw")
pm = pd.read_csv(D / "fpl/fpl_player_match.csv", low_memory=False)
pm = seasoned(pm)
for c in pm.columns[pm.dtypes == object]:
    pm[c] = pm[c].astype(str)
put(pm, "fpl_pm")
odds = []
for f in sorted((D / "external/odds/football-data").glob("E0_*.csv")):
    if f.stem == "E0_2627":
        continue
    o = pd.read_csv(f, encoding="latin-1")
    o["season"] = f"20{f.stem[3:5]}-{f.stem[5:7]}"
    odds.append(o)
o = pd.concat(odds, ignore_index=True)
pick = lambda *c: o[[x for x in c if x in o]].bfill(axis=1).iloc[:, 0]
put(pd.DataFrame({"season": o.season, "date": pd.to_datetime(o.Date, dayfirst=True), "home": o.HomeTeam, "away": o.AwayTeam,
                  "hg": o.FTHG, "ag": o.FTAG, "oh": pick("AvgH", "BbAvH"), "od": pick("AvgD", "BbAvD"), "oa": pick("AvgA", "BbAvA"),
                  "o25": pick("Avg>2.5", "BbAv>2.5"), "u25": pick("Avg<2.5", "BbAv<2.5"),
                  "ch": o.get("AvgCH"), "cd": o.get("AvgCD"), "ca": o.get("AvgCA"), "co25": o.get("AvgC>2.5"), "cu25": o.get("AvgC<2.5")})
    .dropna(subset=["home"]), "odds")
put(seasoned(pd.concat([pd.read_parquet(p) for p in sorted((D / "analysis/full_xp").glob("*.parquet"))])), "full_xp")
put(seasoned(pd.read_parquet(D / "analysis/availability_predictions.parquet")), "avail")
put(pd.concat([seasoned(pd.read_parquet(D / f"analysis/xp_predictions_{t}.parquet")) for t in ("dev", "sealed")]), "xp_pred")
json.dump(log, open(S / "MANIFEST.json", "w"), indent=1)
print(json.dumps(log, indent=1))
