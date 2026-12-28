#!/usr/bin/env python3
"""Runs models v3 and v4 beside the live model (analysis/52_forecast_v3.py -> data/forecasts_v3,
analysis/57_forecast_v4.py -> data/forecasts_v4).
v3 is for review only. v4 is too, until pipeline/live_model.txt says v4 for the next deadline: then publish_v4.py puts each v4 run on the site.

Started hourly by the task "xFPL v3 review" (pipeline/register_v3_review.ps1; not registered by default). For the next deadline:
  early  once the live forecast for it exists (so the tables are current)
  final  26 to 2 hours before it, on an FPL snapshot at most 13 h old: the forecast v3 is to be judged on
  day    v4 on the snapshot of v3's final run (its version for day-old information)
  late   v4 5 to 2 hours before the deadline, on a new light FPL snapshot: the forecast v4 is to be judged on
v4 is made by 61_forecast_v4dc.py --live (v4 with the defcon and yellow-card models of docs/MODEL_V4DC.md; owner's decision 2026-12-28). If that
fails, 57_forecast_v4.py makes it without them, from the same snapshot.
Each stage runs once; a failed one is retried hourly, at most 4 times. It waits while auto_refresh.py is working. The late run's snapshot is an
ordinary one (as at 20:00); nothing else the live pipeline reads is changed. Each stage costs up to 4 of The Odds API's 500 free monthly credits.
    python pipeline/v3_review.py [--dry-run] [--now 2026-12-28T20:00:00]     Log: data/logs/v3_review.log
"""
import json
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA, LOGS = ROOT / "data", ROOT / "data" / "logs"
STATE = LOGS / "v3_review.json"
sys.path.insert(0, str(ROOT / "pipeline"))
from live_model import live_model  # noqa: E402


def log(msg):
    line = f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ} {msg}"
    print(line)
    with open(LOGS / "v3_review.log", "a", encoding="utf-8") as f:
        f.write(line + "\n")


def refresh_running():
    from auto_refresh import lock_file
    with open(LOGS / "auto_refresh.lock", "a") as f:
        try:
            lock_file(f)
            return False
        except OSError:
            return True


def plan(now, state):
    """(stage, gameweek, snapshot) to run now, or (None, reason, None)."""
    T = lambda s: datetime.strptime(s, "%Y%m%dT%H%M%SZ")
    snap = max(p.name for p in (DATA / "raw" / "fpl_api").iterdir() if (p / "bootstrap.json").exists() and T(p.name) <= now)
    ev = json.loads((DATA / "raw" / "fpl_api" / snap / "bootstrap.json").read_text(encoding="utf-8"))["events"]
    nxt = min(((datetime.strptime(e["deadline_time"], "%Y-%m-%dT%H:%M:%SZ"), e["id"]) for e in ev if datetime.strptime(e["deadline_time"], "%Y-%m-%dT%H:%M:%SZ") > now), default=None)
    if nxt is None:
        return None, "season over", None
    left, gw = nxt[0] - now, nxt[1]
    if not list((DATA / "forecasts").glob(f"forecast_*_gw{gw:02d}_*.json")):
        return None, f"GW{gw}: no live forecast yet, so the tables are not current", None
    s = state.get(str(gw), {})
    stage = "final" if timedelta(hours=2) <= left <= timedelta(hours=26) else "early" if left > timedelta(hours=26) else None
    if stage is None:
        return None, f"GW{gw}: less than 2 h to the deadline", None
    if s.get(stage) == "done" or s.get(stage + "_tries", 0) >= 4:
        return None, f"GW{gw}: {stage} run {'done' if s.get(stage) == 'done' else 'failed 4 times'}", None
    if stage == "final" and now - T(snap) > timedelta(hours=13):
        return None, f"GW{gw}: newest FPL snapshot {snap} is over 13 h old", None
    return stage, gw, snap


def plan_v4(now, state):
    """(stage, gameweek, snapshot or None for a new one), or (None, reason, None). Runs after v3's plan has nothing left to do."""
    T = lambda s: datetime.strptime(s, "%Y%m%dT%H%M%SZ")
    snap = max(p.name for p in (DATA / "raw" / "fpl_api").iterdir() if (p / "bootstrap.json").exists() and T(p.name) <= now)
    ev = json.loads((DATA / "raw" / "fpl_api" / snap / "bootstrap.json").read_text(encoding="utf-8"))["events"]
    nxt = min(((D, e["id"]) for e in ev if (D := datetime.strptime(e["deadline_time"], "%Y-%m-%dT%H:%M:%SZ")) > now), default=None)
    if nxt is None:
        return None, "season over", None
    left, gw = nxt[0] - now, nxt[1]
    s = state.get(str(gw), {})
    if not list((DATA / "forecasts").glob(f"forecast_*_gw{gw:02d}_*.json")):
        return None, f"GW{gw}: no live forecast yet", None
    todo = lambda x: s.get(x) != "done" and s.get(x + "_tries", 0) < 4
    if timedelta(hours=2) <= left <= timedelta(hours=5):
        return ("late", gw, None) if todo("v4_late") else (None, f"GW{gw}: late v4 run finished or failed 4 times", None)
    day = s.get("final_snapshot") if s.get("final") == "done" else None
    if day and left > timedelta(hours=5) and nxt[0] - T(day) > timedelta(hours=12) and todo("v4_day"):
        return "day", gw, day
    return None, f"GW{gw}: no v4 run due", None


def run_v4(now, state):
    stage, gw, snap = plan_v4(now, state)
    if stage is None:
        print(gw)
        return 0
    if "--dry-run" in sys.argv:
        print(f"would run: GW{gw} v4 {stage}, snapshot {snap or 'new'}")
        return 0
    s, k = state.setdefault(str(gw), {}), "v4_" + stage
    s[k + "_tries"] = s.get(k + "_tries", 0) + 1
    STATE.write_text(json.dumps(state, indent=1))
    fc, plain = str(ROOT / "analysis" / "61_forecast_v4dc.py"), str(ROOT / "analysis" / "57_forecast_v4.py")
    with open(LOGS / "v4_forecast.log", "a", encoding="utf-8") as f:
        f.write(f"\n=== GW{gw} {stage} {now:%Y-%m-%dT%H:%M:%SZ}\n")
        f.flush()
        go = lambda *a: subprocess.run([sys.executable, "-W", "ignore", *a], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
        if stage == "late":
            go(str(ROOT / "pipeline" / "06_fetch_fpl_live.py"), "--skip-players")       # if it fails, the newest snapshot is used (the script's age gate decides)
            snap = max(p.name for p in (DATA / "raw" / "fpl_api").iterdir() if (p / "bootstrap.json").exists())
            go(str(ROOT / "analysis" / "52_forecast_v3.py"), "odds")
        opt = ("--snapshot", snap, "--version", "last" if stage == "late" else "24")
        rc = go(fc, "forecast", "--live", *opt)
        fell = rc != 0
        if fell:
            rc = go(plain, *opt)
    if fell:
        log(f"GW{gw} {stage}: 61_forecast_v4dc.py failed, v4 made without the new defcon and yellow-card models (log data/logs/v4_forecast.log)")
    s.update({k: "done" if rc == 0 else f"failed rc={rc}", k + "_snapshot": snap})
    STATE.write_text(json.dumps(state, indent=1))
    log(f"GW{gw} {stage} v4 forecast from {snap}: " + ("written to data/forecasts_v4" if rc == 0 else f"failed rc={rc} (log data/logs/v4_forecast.log)"))
    if live_model() != "v4":
        return rc
    from publish_v4 import publish
    ok, why = publish(gw, snap) if rc == 0 else (False, "the run failed")
    log(f"GW{gw} {stage} v4 " + (f"published: {why}" if ok else f"NOT published, the site keeps the forecast it has: {why}"))
    if not ok and stage == "late":
        from auto_refresh import notify
        notify("xFPL", f"GW{gw}: the late v4 forecast was not published. See data/logs/v3_review.log")
    if not ok and rc == 0 and stage == "late":            # a good run that did not reach the site: run again next hour, on a new snapshot
        s[k] = "not published"
        STATE.write_text(json.dumps(state, indent=1))
    return rc if rc else 0 if ok else 1


def main():
    now = datetime.fromisoformat(sys.argv[sys.argv.index("--now") + 1]) if "--now" in sys.argv else datetime.now(timezone.utc).replace(tzinfo=None)
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    stage, gw, snap = plan(now, state)
    if refresh_running():
        print("auto_refresh is working; waiting")
        return 0
    if plan_v4(now, state)[0] == "late":                  # time matters most here, so before any v3 retry
        return run_v4(now, state)
    if stage is None:
        print(gw)
        return run_v4(now, state)
    if "--dry-run" in sys.argv:
        print(f"would run: GW{gw} {stage}, snapshot {snap}")
        return 0
    s = state.setdefault(str(gw), {})
    s[stage + "_tries"] = s.get(stage + "_tries", 0) + 1
    STATE.write_text(json.dumps(state, indent=1))
    script = str(ROOT / "analysis" / "52_forecast_v3.py")
    with open(LOGS / "v3_forecast.log", "a", encoding="utf-8") as f:
        f.write(f"\n=== GW{gw} {stage} {now:%Y-%m-%dT%H:%M:%SZ}\n")
        f.flush()
        subprocess.run([sys.executable, "-W", "ignore", script, "odds"], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT)      # without odds v3 falls back to v2's rates
        rc = subprocess.run([sys.executable, "-W", "ignore", script, "forecast", "--snapshot", snap], cwd=ROOT, stdout=f, stderr=subprocess.STDOUT).returncode
    s.update({stage: "done" if rc == 0 else f"failed rc={rc}", stage + "_snapshot": snap})
    STATE.write_text(json.dumps(state, indent=1))
    log(f"GW{gw} {stage} v3 review forecast from {snap}: " + ("written to data/forecasts_v3" if rc == 0 else f"failed rc={rc} (log data/logs/v3_forecast.log)"))
    return rc or run_v4(now, state)


if __name__ == "__main__":
    sys.exit(main())
