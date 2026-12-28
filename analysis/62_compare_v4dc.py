#!/usr/bin/env python3
"""REVIEW ONLY. v4dc against v4 from the same FPL snapshot -> docs/MODEL_V4DC_REVIEW.md. Scores nothing.
    python analysis/62_compare_v4dc.py [snapshot] [--test]     # --test: the gameweek 17 replay in data/forecasts_v4dc/test"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
args = sys.argv[1:]
test = "--test" in args
args = [a for a in args if a != "--test"]
new = ROOT / "data/forecasts_v4dc" / ("test" if test else "")
old = new / "v4" if test else ROOT / "data/forecasts_v4"
f = sorted(new.glob(f"forecast_*{args[0]}*.json" if args else "forecast_*.json"))[-1]
if not (old / f.name).exists():
    sys.exit(f"no v4 forecast {f.name} in {old}: the two must come from the same snapshot")
B, A = json.loads(f.read_text(encoding="utf-8")), json.loads((old / f.name).read_text(encoding="utf-8"))
a, b = pd.read_parquet((old / f.name).with_suffix(".parquet")), pd.read_parquet(f.with_suffix(".parquet"))
k, c = ["element", "fixture"], ["xp", "xp_full", "e_dc", "e_dc_sub", "p_start", "p_sub"]
c = [x for x in c if x in a]
i = pd.read_parquet(f.parent / f.name.replace("forecast_", "inputsdc_").replace(".json", ".parquet"))
j = b[k + ["round", "position", "team_id", "opp_id", "was_home"] + c].merge(a[k + c], on=k, suffixes=("", "_4"), validate="1:1").merge(i[k + ["dcv", "dcs_n", "dcs_m"]], on=k, validate="1:1")
assert len(j) == len(a) == len(b)
short, P = {x["id"]: x["short"] for x in B["teams"]}, {p["id"]: p for p in B["players"]}
j["d"], j["dd"] = j.xp_full - j.xp_full_4, j.e_dc - j.e_dc_4
t = j["round"].min()
n = j[(j["round"] == t) & (j.position != "GKP")]
r = n[n.p_start > .5]


def tab(x):
    return pd.DataFrame({"player": x.element.map(lambda e: P[e]["name"]), "team": x.team_id.map(short), "opp": x.opp_id.map(short) + np.where(x.was_home, " (H)", " (A)"), "pos": x.position,
                         "team actions here": x.dcv.round(0), "behind his rate": (x.dcs_n / x.dcs_m.where(x.dcs_m > 90)).round(0), "defcon if he starts, v4": x.e_dc_4.round(2), "v4dc": x.e_dc.round(2),
                         "points v4": x.xp_full_4.round(2), "points v4dc": x.xp_full.round(2)}).to_markdown(index=False)


later = j[(j["round"] > t) & (j.position != "GKP") & (j.p_start > .5)]
L = [f"# v4dc review: {f.stem}\n", f"Compared with v4 from the same snapshot ({A['model']['tag']} against {B['model']['tag']}). {'A replay made after the deadline from inputs cut at it, not a real forecast. ' if test else ''}Nothing is scored. Script: analysis/62_compare_v4dc.py.\n",
     f"- Checks: {sum(g['pass'] for g in B['gates'])}/{len(B['gates'])} passed. P(start) identical: {bool(np.allclose(j.p_start, j.p_start_4))}",
     f"- GW{t}, {len(r)} outfield players likely to start: defcon chance changes by {r.dd.abs().mean():.3f} on average (mean {r.dd.mean():+.3f}, {r.dd.min():+.2f} to {r.dd.max():+.2f}); {int((r.dd.abs() > .05).sum())} move by over 5 points",
     f"- Points: mean absolute change {r.d.abs().mean():.3f}, largest {r.d.abs().max():.2f}; top 15 shared {len(set(j[j['round'] == t].nlargest(15, 'xp_full').element) & set(j[j['round'] == t].nlargest(15, 'xp_full_4').element))} of 15",
     f"- By position, mean defcon chance v4 -> v4dc: " + ", ".join(f"{p} {g.e_dc_4.mean():.3f} -> {g.e_dc.mean():.3f}" for p, g in r.groupby("position")),
     f"- Later gameweeks: mean absolute change in the defcon chance {later.dd.abs().mean():.3f}" if len(later) else "- No later gameweeks",
     "- Both forecasts are simulated separately: differences of about 0.03 in the chance and 0.1 in points can be simulation noise\n",
     f"## Largest rises, GW{t}\n", tab(r.nlargest(12, "dd")), "", "## Largest falls\n", tab(r.nsmallest(12, "dd")), ""]
(ROOT / "docs/MODEL_V4DC_REVIEW.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
