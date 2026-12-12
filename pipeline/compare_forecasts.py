#!/usr/bin/env python3
"""Compare two forecast JSONs for the same deadline and snapshot: the laptop's and a cloud shadow run's
(docs/CLOUD_RUN.md, phase 3). Reports gates, coverage and the largest differences; never writes a forecast.

    python pipeline/compare_forecasts.py <reference.json> <candidate.json> [--markdown out.md]

Verdict: IDENTICAL (every number equal), CLOSE (max |xP difference| <= CLOSE_XP and every gate passed in both),
or DIFFERENT. Exit code 0 for IDENTICAL/CLOSE, 1 for DIFFERENT, 2 for unusable input.
"""
import json
import sys
from pathlib import Path

CLOSE_XP = 0.01   # points per player-fixture; Monte-Carlo noise of the simulation is larger than this


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def fixture_rows(fc):
    rows = {}
    for p in fc["players"]:
        for f in p["fixtures"]:
            full = f.get("full") or {}
            rows[(p["id"], f["fixture"])] = {
                "name": p["name"], "xp": f.get("xp"), "full_xp": full.get("xp"), "p_start": f.get("p_start"),
                "pmf": (full.get("pmf") or f.get("pmf") or {}).get("p", []),
            }
    return rows


def main():
    if len(sys.argv) < 3:
        print(__doc__)
        sys.exit(2)
    ref, cand = load(sys.argv[1]), load(sys.argv[2])
    out = []
    say = out.append
    say(f"reference: {Path(sys.argv[1]).name}  generated {ref.get('generated_utc')}")
    say(f"candidate: {Path(sys.argv[2]).name}  generated {cand.get('generated_utc')}")
    for k in ("deadline_gw", "deadline_utc", "snapshot_utc", "season"):
        if ref.get(k) != cand.get(k):
            say(f"UNUSABLE: {k} differs ({ref.get(k)} vs {cand.get(k)})")
            print("\n".join(out))
            sys.exit(2)
    say(f"GW{ref['deadline_gw']} deadline {ref['deadline_utc']}, snapshot {ref['snapshot_utc']}")

    g_ref = {g["name"]: g["pass"] for g in ref.get("gates", [])}
    g_cand = {g["name"]: g["pass"] for g in cand.get("gates", [])}
    gates_ok = all(g_ref.values()) and all(g_cand.values()) and g_ref.keys() == g_cand.keys()
    say(f"gates: reference {sum(g_ref.values())}/{len(g_ref)} passed, candidate {sum(g_cand.values())}/{len(g_cand)} passed")
    for name in sorted(set(g_ref) | set(g_cand)):
        if g_ref.get(name) != g_cand.get(name):
            say(f"  gate differs: {name}: {g_ref.get(name)} vs {g_cand.get(name)}")

    a, b = fixture_rows(ref), fixture_rows(cand)
    only_a, only_b = a.keys() - b.keys(), b.keys() - a.keys()
    say(f"player-fixtures: {len(a)} vs {len(b)}; only in reference {len(only_a)}, only in candidate {len(only_b)}")
    worst, n_exact, diffs = [], 0, {"xp": 0.0, "full_xp": 0.0, "p_start": 0.0, "pmf": 0.0}
    for k in a.keys() & b.keys():
        ra, rb = a[k], b[k]
        exact = True
        for f in ("xp", "full_xp", "p_start"):
            if ra[f] is None and rb[f] is None:
                continue
            d = abs((ra[f] or 0) - (rb[f] or 0))
            diffs[f] = max(diffs[f], d)
            exact &= d == 0
        pa, pb = ra["pmf"], rb["pmf"]
        dp = max((abs(x - y) for x, y in zip(pa, pb)), default=0.0) if len(pa) == len(pb) else 1.0
        diffs["pmf"] = max(diffs["pmf"], dp)
        exact &= dp == 0
        n_exact += exact
        worst.append((abs((ra["full_xp"] or ra["xp"] or 0) - (rb["full_xp"] or rb["xp"] or 0)), ra["name"], k[1]))
    say(f"identical player-fixtures: {n_exact}/{len(a.keys() & b.keys())}")
    say("max |difference|: " + ", ".join(f"{k} {v:.6f}" for k, v in diffs.items()))
    for d, name, fx in sorted(worst, reverse=True)[:5]:
        if d > 0:
            say(f"  {name} (fixture {fx}): full xP differs by {d:.6f}")

    coverage = not only_a and not only_b
    if coverage and gates_ok and n_exact == len(a):
        verdict = "IDENTICAL"
    elif coverage and gates_ok and max(diffs["xp"], diffs["full_xp"]) <= CLOSE_XP:
        verdict = "CLOSE"
    else:
        verdict = "DIFFERENT"
    say(f"VERDICT: {verdict}")
    print("\n".join(out))
    if "--markdown" in sys.argv:
        md = Path(sys.argv[sys.argv.index("--markdown") + 1])
        md.write_text("## Shadow forecast comparison\n\n```\n" + "\n".join(out) + "\n```\n", encoding="utf-8")
    sys.exit(0 if verdict in ("IDENTICAL", "CLOSE") else 1)


if __name__ == "__main__":
    main()
