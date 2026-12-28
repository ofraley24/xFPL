#!/usr/bin/env python3
"""v3 review forecast against v2 from the same FPL snapshot -> docs/MODEL_V3_REVIEW.md. Compares two forecasts; scores nothing.
    python analysis/53_compare_v3.py [snapshot]"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
f = sorted((ROOT / "data/forecasts_v3").glob(f"forecast_*{sys.argv[1]}*.json" if len(sys.argv) > 1 else "forecast_*.json"))[-1]
B = json.loads(f.read_text(encoding="utf-8"))
v2 = next(p for d in ("forecasts_v2", "forecasts") if (p := ROOT / "data" / d / f.name).exists() and json.loads(p.read_text(encoding="utf-8"))["model"]["tag"].startswith("v2"))
a, b = pd.read_parquet(v2.with_suffix(".parquet")), pd.read_parquet(f.with_suffix(".parquet"))
k, c = ["element", "fixture"], ["xp", "xp_full", "p_start", "p_sub", "xg_for_pi", "p_cs_team"]
j = a[k + ["round", "position", "team_id", "opp_id", "was_home", "flag_scale"] + c].merge(b[k + c], on=k, suffixes=("", "_3"), validate="1:1")
t = j["round"].min()
short, nm = {x["id"]: x["short"] for x in B["teams"]}, {p["id"]: p["name"] for p in B["players"]}
own = {p["id"]: p["own"] for p in B["players"]}
n, late = j[j["round"] == t].copy(), j[j["round"] > t]
n["d"], n["own"] = n.xp_full_3 - n.xp_full, n.element.map(own)
info = json.loads((f.parent / f.name.replace("forecast_", "inputs_")).read_text(encoding="utf-8"))


def tab(x):
    return pd.DataFrame({"player": x.element.map(nm), "team": x.team_id.map(short), "opp": x.opp_id.map(short) + np.where(x.was_home, " (H)", " (A)"), "own %": x.own, "points v2": x.xp_full.round(2),
                         "points v3": x.xp_full_3.round(2), "change": x.d.round(2), "P(start) v2": x.p_start.round(2), "P(start) v3": x.p_start_3.round(2), "given start v2": x.xp.round(2), "given start v3": x.xp_3.round(2)}).to_markdown(index=False)


big = n[n[["xp_full", "xp_full_3"]].max(axis=1) > 1]
L = [f"# v3 review: {f.stem}\n", "Two forecasts from the same FPL snapshot; nothing is scored. Script: analysis/53_compare_v3.py.\n",
     f"- Gates: {sum(g['pass'] for g in B['gates'])}/{len(B['gates'])}; model {B['model']['tag']}", f"- Own odds: {len(info['own_odds'])} matches; cup matches this season: {info['cup_matches']}; players without squad history: {info['players_not_in_dataset']} of {info['players']}",
     f"- GW{t}, {len(big)} players above 1 point: correlation {np.corrcoef(big.xp_full, big.xp_full_3)[0, 1]:.3f}, mean absolute change {big.d.abs().mean():.2f}, mean change {big.d.mean():+.3f}",
     f"- Later gameweeks: largest change in xP given a start {(late.xp_3 - late.xp).abs().max():.3f}, in P(start) {(late.p_start_3 - late.p_start).abs().max():.3f} (should be simulation noise and zero)\n",
     f"## Top 15 by v3, GW{t}\n", tab(n.nlargest(15, "xp_full_3")), "", f"{len(set(n.nlargest(15, 'xp_full').element) & set(n.nlargest(15, 'xp_full_3').element))} of 15 are also v2's.\n",
     "## Largest rises\n", tab(n.nlargest(12, "d")), "", "## Largest falls\n", tab(n.nsmallest(12, "d")), "", f"## Expected goals, GW{t}\n"]
h = n[n.was_home.astype(bool)].drop_duplicates("fixture").set_index("fixture")
w = n[~n.was_home.astype(bool)].drop_duplicates("fixture").set_index("fixture")
L += [pd.DataFrame({"match": h.team_id.map(short) + "-" + h.opp_id.map(short), "v2": h.xg_for_pi.round(2).astype(str) + "-" + w.xg_for_pi.round(2).astype(str), "v3": h.xg_for_pi_3.round(2).astype(str) + "-" + w.xg_for_pi_3.round(2).astype(str)}).to_markdown(index=False), ""]
(ROOT / "docs/MODEL_V3_REVIEW.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
