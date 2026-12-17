#!/usr/bin/env python3
"""Export the current forecast as a CSV for Onside's Open xPts Benchmark (onsidearena.com/vs/fantasy-football-hub).

Source: the forecast the website shows, chosen as xfpl-web/scripts/sync-data.mjs does: the newest
data/forecasts/forecast_*.json, or the newest flags_*.json for the same deadline if it is newer (flags refresh).
Output: data/onside/quantfpl_gw<NN>_predicted_points.csv, two columns:
  player_id         FPL element id
  predicted_points  full expectation for the deadline gameweek, P(start) x xP|start + P(sub) x xP|sub,
                    summed over the player's fixtures in that gameweek (double gameweeks summed)
One file per gameweek, overwritten by each refresh, so it always matches the live site. Read-only on the forecasts.
Run by pipeline/auto_refresh.py after each refresh and flags refresh; can be run by hand.
"""
import csv
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FC = ROOT / "data" / "forecasts"
OUT = ROOT / "data" / "onside"
FORECAST = re.compile(r"^forecast_(.+_gw\d+)_(\d{8}T\d{6}Z)\.json$")


def current_forecast():
    files = sorted(f.name for f in FC.glob("forecast_*.json") if FORECAST.match(f.name))
    if not files:
        return None
    latest = files[-1]
    key, snap = FORECAST.match(latest).groups()
    flags = sorted(f.name for f in FC.glob(f"flags_{key}_*.json"))
    if flags and flags[-1][-21:-5] > snap:
        latest = flags[-1]
    return FC / latest


def main():
    src = current_forecast()
    if src is None:
        print("onside export: no forecast found")
        return 1
    f = json.loads(src.read_text(encoding="utf-8"))
    gw = int(f["deadline_gw"])
    rows = sorted((int(p["id"]), round(sum(x["full"]["xp"] for x in p["fixtures"] if x["gw"] == gw), 3))
                  for p in f["players"])
    OUT.mkdir(parents=True, exist_ok=True)
    out = OUT / f"quantfpl_gw{gw:02d}_predicted_points.csv"
    tmp = out.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["player_id", "predicted_points"])
        w.writerows(rows)
    tmp.replace(out)
    print(f"onside export: {src.name} -> {out.relative_to(ROOT)} ({len(rows)} players, "
          f"{sum(r[1] > 0 for r in rows)} non-zero; deadline {f['deadline_utc']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
