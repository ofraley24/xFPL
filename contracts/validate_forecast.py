#!/usr/bin/env python3
"""Validate a forecast file against contracts/forecast.schema.json, plus the internal-consistency checks a schema cannot express.

    python contracts/validate_forecast.py data/forecasts/forecast_2026-27_gw12_<snapshot>.json
    python contracts/validate_forecast.py path/to/forecast.json --quiet

Needs `pip install jsonschema`. Exit code 0 = valid, 1 = invalid. Prints at most 20 problems.
"""
import json
import sys
from pathlib import Path

from jsonschema import Draft202012Validator

SCHEMA = Path(__file__).resolve().parent / "forecast.schema.json"


def consistency(doc):
    """Cross-field rules JSON Schema cannot express."""
    errs = []
    team_ids = {t["id"] for t in doc["teams"]}
    fix = {f["id"]: f for f in doc["fixtures"]}
    gws = set(doc["gameweeks"])
    for f in doc["fixtures"]:
        if f["gw"] not in gws:
            errs.append(f"fixture {f['id']}: gw {f['gw']} not in gameweeks")
        if f["home"] not in team_ids or f["away"] not in team_ids:
            errs.append(f"fixture {f['id']}: unknown team id")
    seen = set()
    for p in doc["players"]:
        if p["id"] in seen:
            errs.append(f"player {p['id']}: duplicate id")
        seen.add(p["id"])
        if p["team"] not in team_ids:
            errs.append(f"player {p['id']} ({p['name']}): unknown team {p['team']}")
        for x in p["fixtures"]:
            tag = f"player {p['id']} ({p['name']}) gw{x['gw']} fixture {x['fixture']}"
            if x["gw"] not in gws:
                errs.append(f"{tag}: gw not in gameweeks")
            if x["fixture"] not in fix:
                errs.append(f"{tag}: fixture id not in fixtures")
            for name, pm in (("pmf", x["pmf"]), ("full.pmf", x["full"]["pmf"])):
                s = sum(pm["p"])
                if abs(s - 1) > 2e-3:
                    errs.append(f"{tag}: {name} sums to {s:.4f}")
            ps, pb = x["p_start"], x["p_sub"]
            if ps is not None and pb is not None and ps + pb > 1 + 1e-6:
                errs.append(f"{tag}: p_start + p_sub = {ps + pb:.3f} > 1")
            if x["q10"] is not None and x["q50"] is not None and x["q90"] is not None and not (x["q10"] <= x["q50"] <= x["q90"]):
                errs.append(f"{tag}: quantiles not ordered")
    return errs


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) != 1:
        sys.exit(__doc__)
    doc = json.loads(Path(args[0]).read_text())
    v = Draft202012Validator(json.loads(SCHEMA.read_text()))
    errs = [f"{'/'.join(map(str, e.absolute_path)) or '<root>'}: {e.message[:200]}"
            for e in sorted(v.iter_errors(doc), key=lambda e: list(map(str, e.absolute_path)))]
    if not errs:               # consistency checks assume the shape is right
        errs = consistency(doc)
    for e in errs[:20]:
        print("INVALID", e)
    if len(errs) > 20:
        print(f"... and {len(errs) - 20} more")
    if errs:
        sys.exit(1)
    if "--quiet" not in sys.argv:
        print(f"OK: {args[0]} ({len(doc['players'])} players, schema_version {doc['schema_version']})")


if __name__ == "__main__":
    main()
