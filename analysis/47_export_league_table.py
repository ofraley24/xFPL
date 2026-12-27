#!/usr/bin/env python3
"""Website export for the predicted Premier League table: the current season simulation and the backtest evidence.

Inputs
  --table     a current-season simulation written by analysis/38_league_table.py --current (default
              data/league_table/current_table.json), or one with the same fields.
  data/league_table/season_backtest.csv   from 38_league_table.py --backtest.

Output: data/forecasts/league_table.json, copied to the website by xfpl-web/scripts/sync-data.mjs.

The backtest summary uses the model at the rating-noise setting the current simulation was run with (meta.sigma, chosen
on 2015-16..2018-19), and reports only the held-out seasons 2019-20..2025-26 at each checkpoint (rounds played of 38).
Exact parameter values are not exported, in line with the method page.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
LT = ROOT / "data" / "league_table"
OUT = ROOT / "data" / "forecasts" / "league_table.json"
TEST_FROM = 2019
BINS = {"p_bottom3": [0, .05, .15, .3, .5, .7, .9, 1.0001],
        "p_top4": [0, .05, .15, .3, .5, .7, .9, 1.0001],
        "p_title": [0, .05, .15, .3, .5, .7, .9, 1.0001]}
Y = {"p_bottom3": "y_bottom3", "p_top4": "y_top4", "p_title": "y_title"}


def num(v, d):
    """Rounded float, or None for NaN (points-per-game has no probabilities or intervals)."""
    v = float(v)
    return None if np.isnan(v) else round(v, d)


def fpl_names(season):
    cw = pd.read_csv(ROOT / "data/crosswalk/team_crosswalk.csv")
    cw = cw[cw.season == season].set_index("us_team").fpl_team_id
    t = pd.read_csv(ROOT / "data/fpl/fpl_teams.csv")
    t = t[t.season == season].set_index("id")
    return {us: {"id": int(i), "name": t.loc[i, "name"], "short": t.loc[i, "short_name"]} for us, i in cw.items()}


def reliability(df, p):
    g = df.groupby(pd.cut(df[p], BINS[p], right=False), observed=True)
    out = []
    for _, b in g:
        if len(b) < 10:
            continue
        n, k = len(b), int(b[Y[p]].sum())
        obs, z = k / n, 1.96
        c = (obs + z * z / (2 * n)) / (1 + z * z / n)                     # Wilson 95% interval
        h = z * np.sqrt(obs * (1 - obs) / n + z * z / (4 * n * n)) / (1 + z * z / n)
        out.append({"pred": round(float(b[p].mean()), 4), "obs": round(obs, 4), "n": n,
                    "lo": round(max(c - h, 0), 4), "hi": round(min(c + h, 1), 4)})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--table", default=str(LT / "current_table.json"))
    ap.add_argument("--out", default=str(OUT))
    a = ap.parse_args()
    cur = json.loads(Path(a.table).read_text())
    meta = cur["meta"]
    season = meta.get("season", "2026-27")
    names = fpl_names(season)
    sigma = meta["sigma"]

    teams = []
    for t in cur["teams"]:
        nm = names[t["team"]]
        teams.append({**nm, "played": t.get("played"), "pts_now": t["pts_now"], "gd": t.get("gd"),
                      "pos_now": t.get("pos_now"), "exp_pts": round(t["exp_pts"], 2), "p10": t["p10"], "p90": t["p90"],
                      "exp_pos": round(t["exp_pos"], 2), "p_title": t.get("p_title"), "p_top4": t["p_top4"],
                      "p_top5": t.get("p_top5"), "p_releg": t["p_releg"], "pos_dist": t["pos_dist"],
                      "att": None if t.get("att") is None else round(t["att"], 4),
                      "def": None if t.get("def") is None else round(t["def"], 4)})

    wi = cur.get("what_if_relegated")
    what_if = wi and {"id": names[wi["team"]]["id"], "teams": [
        {"id": names[t["team"]]["id"], "exp_pos": round(t["exp_pos"], 2),
         **{k: t[k] for k in ("p_title", "p_top4", "p_top5", "p_releg", "pos_dist")}} for t in wi["teams"]]}

    bt = pd.read_csv(LT / "season_backtest.csv")
    test = bt[bt.season >= TEST_FROM]
    model = test[test.method == f"model s={sigma}"]
    seasons = model.groupby(["league", "season"]).ngroups
    checks = []
    for k, g in test.groupby("k"):
        row = {"k": int(k)}
        for meth, key in ((f"model s={sigma}", "model"), ("closing odds (hindsight)", "odds"), ("points per game", "ppg")):
            x = g[g.method == meth]
            row[key] = {"mae": num((x.exp_pts - x.act_pts).abs().mean(), 3), "rps": num(x.rps.mean(), 4),
                        "cov80": num(x.in80.astype(float).mean(), 4)}
            if meth != "points per game":
                row[key]["brier_bottom3"] = num(((x.p_bottom3 - x.y_bottom3) ** 2).mean(), 4)
        checks.append(row)
    k16 = model[model.k == 16]
    rel = {p: reliability(k16, p) for p in BINS}
    rel_all = {p: reliability(model, p) for p in BINS}

    out = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "season": season,
           "meta": {k: meta.get(k) for k in ("as_of", "as_of_ratings", "matches_played", "played", "n_sims", "note")},
           "teams": teams,
           "what_if_relegated": what_if,
           "backtest": {"league_seasons": int(seasons), "seasons_total": int(bt[bt.method == f"model s={sigma}"]
                                                                              .groupby(["league", "season"]).ngroups),
                        "leagues": sorted(model.league.unique().tolist()), "test_from": f"{TEST_FROM}-{(TEST_FROM + 1) % 100:02d}",
                        "checkpoints": checks, "reliability_k16": rel, "reliability_all": rel_all,
                        "n_teams_k16": int(len(k16))}}
    Path(a.out).write_text(json.dumps(out, indent=1))
    print(f"wrote {a.out}: {len(teams)} teams, {seasons} held-out league-seasons")


if __name__ == "__main__":
    main()
