#!/usr/bin/env python3
"""v4 review forecast against v3 from the same FPL snapshot (else v3's newest for that gameweek) -> docs/MODEL_V4_REVIEW.md. Scores nothing.
    python analysis/58_compare_v4.py [snapshot]"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
f = sorted((ROOT / "data/forecasts_v4").glob(f"forecast_*{sys.argv[1]}*.json" if len(sys.argv) > 1 else "forecast_*.json"))[-1]
v3 = ROOT / "data/forecasts_v3" / f.name
if not v3.exists():
    v3 = sorted((ROOT / "data/forecasts_v3").glob(f.name.rsplit("_", 1)[0] + "_*.json"))[-1]
B = json.loads(f.read_text(encoding="utf-8"))
note = json.loads((f.parent / f.name.replace("forecast_", "inputs4_")).read_text(encoding="utf-8"))
a, b = pd.read_parquet(v3.with_suffix(".parquet")), pd.read_parquet(f.with_suffix(".parquet"))
k, c = ["element", "fixture"], ["xp_full", "p_start", "p_sub"]
j = a[k + ["round", "position", "team_id", "opp_id", "was_home"] + c].merge(b[k + c + ["flag_scale"]], on=k, suffixes=("", "_4"))
t = b["round"].min()
short, P = {x["id"]: x["short"] for x in B["teams"]}, {p["id"]: p for p in B["players"]}
n, late = j[j["round"] == t].copy(), j[j["round"] > t]
n["d"], n["own"] = n.xp_full_4 - n.xp_full, n.element.map(lambda i: P[i]["own"])


def tab(x):
    return pd.DataFrame({"player": x.element.map(lambda i: P[i]["name"]), "team": x.team_id.map(short), "opp": x.opp_id.map(short) + np.where(x.was_home, " (H)", " (A)"), "own %": x.own, "flag": x.flag_scale,
                         "points v3": x.xp_full.round(2), "points v4": x.xp_full_4.round(2), "P(start) v3": x.p_start.round(2), "P(start) v4": x.p_start_4.round(2)}).to_markdown(index=False)


big = n[n[["xp_full", "xp_full_4"]].max(axis=1) > 1]
top3, top4 = set(n.nlargest(15, "xp_full").element), n.nlargest(15, "xp_full_4")
xi3, xi4 = (set(zip(n.team_id[i], n.element[i])) for i in (n.groupby(["fixture", "team_id"])[q].rank(ascending=False) <= 11 for q in ("p_start", "p_start_4")))
L = [f"# v4 review: {f.stem}\n", f"Compared with v3 ({v3.stem}). Nothing is scored. Script: analysis/58_compare_v4.py.\n",
     f"- Checks: {sum(g['pass'] for g in B['gates'])}/{len(B['gates'])} passed; model {B['model']['tag']}; snapshot {note['snapshot_hours_before_deadline']} h before the deadline",
     f"- GW{t}, {len(big)} players above 1 point: correlation {np.corrcoef(big.xp_full, big.xp_full_4)[0, 1]:.3f}, mean absolute change {big.d.abs().mean():.2f}, mean change {big.d.mean():+.3f}",
     f"- Likeliest elevens: {len(xi4 - xi3)} of {len(xi4)} players differ; top 15: {len(top3 & set(top4.element))} of 15 shared",
     f"- Later gameweeks: largest change in P(start) {(late.p_start_4 - late.p_start).abs().max():.3f}" + (" (should be zero)" if v3.name == f.name else ""),
     f"- Inputs missing more often than in training: {note['missing_more_than_in_training'] or 'none'}\n",
     f"## Top 15 by v4, GW{t}\n", tab(top4), "", "## Largest rises\n", tab(n.nlargest(12, "d")), "", "## Largest falls\n", tab(n.nsmallest(12, "d")), ""]
(ROOT / "docs/MODEL_V4_REVIEW.md").write_text("\n".join(L), encoding="utf-8")
print("\n".join(L))
