#!/usr/bin/env python3
"""v2 review forecast (data/forecasts_v2) against the live forecast from the same FPL snapshot. Prints, and writes docs/MODEL_V2_REVIEW.md.
No results are used: this compares two forecasts, it does not score them."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
f = sorted((ROOT / "data/forecasts_v2").glob("forecast_*.json"))[-1]
A, B = json.loads((ROOT / "data/forecasts" / f.name).read_text()), json.loads(f.read_text())


def shape(x):
    """Key structure of a JSON value (first element of lists; distributions vary in length)."""
    return {k: shape(v) for k, v in x.items()} if isinstance(x, dict) else [shape(x[0])] if isinstance(x, list) and x and isinstance(x[0], dict) else type(x).__name__ if isinstance(x, (list, dict)) else "value"


L = [f"# v2 review: {f.stem}\n", "Two forecasts from the same FPL snapshot; no 2026-27 results are scored. Script: analysis/50_compare_v2.py.\n",
     f"- File structure identical to the live forecast: {shape(A) == shape(B)}; same players: {[p['id'] for p in A['players']] == [p['id'] for p in B['players']]}",
     f"- Gates: {sum(g['pass'] for g in B['gates'])}/{len(B['gates'])}; model {B['model']['tag']}, fitted {B['model']['created_utc']}\n"]
short = {t["id"]: t["short"] for t in B["teams"]}
la, lb = (pd.read_parquet(ROOT / d / (f.stem + ".parquet")) for d in ("data/forecasts", "data/forecasts_v2"))
nm = {p["id"]: p["name"] for p in B["players"]}
k = ["element", "fixture"]
c = ["xp", "xp_full", "p_start", "p_sub", "e_dc", "e_goals", "e_assists", "p_cs", "e_bonus", "e_minutes", "e_minutes_sub", "xp_sub", "xg_for_pi"]
j = la[k + ["round", "horizon", "position", "team_id", "opp_id", "was_home", "in_xi", *c]].merge(lb[k + c], on=k, suffixes=("", "_v2"), validate="1:1")
t = j["round"].min()
n, w = j[j["round"] == t], j.groupby("element").agg(position=("position", "first"), team_id=("team_id", "first"), live=("xp_full", "sum"), v2=("xp_full_v2", "sum"))
xi = n[n.in_xi.astype(bool)]
row = lambda g: {f"{a} {m}": round(g[a + s].mean(), 3) for a in ("xp", "e_goals", "e_assists", "p_cs", "e_bonus", "e_dc", "e_minutes") for m, s in (("live", ""), ("v2", "_v2"))}
L += [f"## Probable starters, GW{t}, mean given a start\n", pd.DataFrame({**{p: row(g) for p, g in xi.groupby("position")}, "all": row(xi)}).to_markdown(), ""]
big = n[n[["xp_full", "xp_full_v2"]].max(axis=1) > 1]
L += [f"Agreement on full expected points, GW{t}, players above 1 point ({len(big)}): correlation {np.corrcoef(big.xp_full, big.xp_full_v2)[0, 1]:.3f}, mean absolute difference {(big.xp_full - big.xp_full_v2).abs().mean():.2f}",
      f"Substitute minutes: live {n.e_minutes_sub.mean():.1f}, v2 {n.e_minutes_sub_v2.mean():.1f}\n"]


def tab(x, a="xp_full", b="xp_full_v2"):
    return pd.DataFrame({"player": x.element.map(nm), "team": x.team_id.map(short), "pos": x.position, "opp": x.opp_id.map(short) + np.where(x.was_home, " (H)", " (A)"),
                         "live": x[a].round(2), "v2": x[b].round(2), "change": (x[b] - x[a]).round(2), "P(start) live": x.p_start.round(2), "P(start) v2": x.p_start_v2.round(2),
                         "given start live": x.xp.round(2), "given start v2": x.xp_v2.round(2)}).to_markdown(index=False)


L += [f"## Top 15 by v2 full expected points, GW{t}\n", tab(n.nlargest(15, "xp_full_v2")), "", f"Of the live top 15, {len(set(n.nlargest(15, 'xp_full').element) & set(n.nlargest(15, 'xp_full_v2').element))} are in v2's top 15.\n"]
q = n.assign(ch=n.xp_full_v2 - n.xp_full)
L += ["## Largest rises\n", tab(q.nlargest(12, "ch")), "", "## Largest falls\n", tab(q.nsmallest(12, "ch")), ""]
w["change"] = w.v2 - w.live
w = w.assign(player=w.index.map(nm), team=w.team_id.map(short))[["player", "team", "position", "live", "v2", "change"]].round(1)
L += ["## Eight-gameweek totals, top 15 by v2\n", w.nlargest(15, "v2").to_markdown(index=False), ""]
fa, fb = (pd.DataFrame(x["fixtures"]).query("gw == @t").set_index("id") for x in (A, B))
fx = pd.DataFrame({"match": fb.home.map(short) + "-" + fb.away.map(short), "home CS live": fa.cs_home, "home CS v2": fb.cs_home, "away CS live": fa.cs_away, "away CS v2": fb.cs_away,
                   "goals live": fa.xg_home.round(2).astype(str) + "-" + fa.xg_away.round(2).astype(str), "goals v2": fb.xg_home.round(2).astype(str) + "-" + fb.xg_away.round(2).astype(str)})
L += [f"## Clean-sheet chances and expected goals, GW{t}\n", fx.to_markdown(index=False), ""]
(ROOT / "docs/MODEL_V2_REVIEW.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
