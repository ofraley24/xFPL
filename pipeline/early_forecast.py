#!/usr/bin/env python3
"""Early forecast: the next gameweeks, forecast while the current one is still being played (docs/EARLY_FORECAST.md).

The live forecast waits until every match of the gameweek is confirmed. This makes a separate one the morning after each
matchday, from the matches played so far, with the same data steps, features, model (v2) and gates. It is written to
data/forecasts_early, never to data/forecasts, so the track record, the flags refresh, the v3/v4 runs and the Onside export do
not see it. The site offers it beside the live forecast until that gameweek's own forecast is published.
Run by auto_refresh.py (which deploys the site afterwards and holds the lock); by hand:

    python pipeline/early_forecast.py --check   # report whether one is due; exit 0 due, 3 not due
    python pipeline/early_forecast.py           # make it if due (exit 3 if not); --force makes it anyway

Due when all of these hold:
  * the next deadline is over an hour away and has no forecast in data/forecasts yet;
  * a match of the current gameweek has been played, and none kicked off before today (UK) is unfinished;
  * it is 05:00 (UK) or later: the detailed match data arrive overnight;
  * no match is being played or starts within 45 minutes (a run takes about 15 and holds up the other updates);
  * at most MAX_MISSING played matches lack detailed data (shots, line-ups) in the team ratings, as counted by the league table
    update, which runs first. Gate G2 of 49 --early has the same limit. Such a match counts through FPL's own data only
    (minutes, starts, points), and the forecast says how many there are;
  * detailed data have been added since the last early forecast for this deadline, and the last attempt was over 2 hours ago.
Exit codes: 0 written, 3 nothing to do, 1 a step or a gate failed (the previous early forecast stays).
"""
import json
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

import table_update as TU
from live_model import live_model

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = DATA / "forecasts_early"
LOG = DATA / "logs" / "early_forecast.log"
STATE = DATA / "logs" / "early_forecast_state.json"
UK = ZoneInfo("Europe/London")
RETRY_H, FROM_HOUR = 2, 5
MAX_MISSING = 2      # = EARLY_MISSING in analysis/49_forecast_v2.py
T = lambda s: datetime.fromisoformat(s.replace("Z", "+00:00"))
played = lambda f: bool(f["finished"] or f["finished_provisional"])


def fpl(path):
    r = requests.get(f"https://fantasy.premierleague.com/api/{path}/", headers=TU.HEADERS, timeout=30)
    r.raise_for_status()
    return r.json()


def decide(now, events, fixtures, has_final, rated, state):
    """(due, why, next gameweek). Pure: everything it needs is passed in."""
    nxt = min((e for e in events if T(e["deadline_time"]) > now), key=lambda e: e["deadline_time"], default=None)
    if nxt is None:
        return False, "season over", None
    gw = nxt["id"]
    if T(nxt["deadline_time"]) - now <= timedelta(hours=1):
        return False, f"GW{gw}: under an hour to the deadline", gw
    if has_final(gw):
        return False, f"GW{gw}: its forecast is already published", gw
    fx = [f for f in fixtures if f["event"] == gw - 1 and f["kickoff_time"]]
    done = [f for f in fx if played(f)]
    if not done:
        return False, f"GW{gw - 1}: no match played yet", gw
    uk = now.astimezone(UK)
    midnight = uk.replace(hour=0, minute=0, second=0, microsecond=0)
    if any(T(f["kickoff_time"]) < midnight and not played(f) for f in fx):
        return False, f"GW{gw - 1}: a match from an earlier day is not finished", gw
    if not any(T(f["kickoff_time"]) < midnight for f in done):
        return False, f"GW{gw - 1}: the first matchday is today; due tomorrow morning", gw
    if uk.hour < FROM_HOUR:
        return False, f"GW{gw}: waiting for {FROM_HOUR:02d}:00 UK time", gw
    if any(not played(f) and T(f["kickoff_time"]) <= now + timedelta(minutes=45) for f in fx):
        return False, f"GW{gw - 1}: a match is on or about to start", gw
    missing = sum(played(f) for f in fixtures) - rated
    if missing > MAX_MISSING:
        return False, f"GW{gw}: waiting for the detailed data of {missing} played matches (at most {MAX_MISSING} may be missing)", gw
    s = state if state.get("gw") == gw else {}
    if s.get("last_attempt_utc") and now - T(s["last_attempt_utc"]) < timedelta(hours=RETRY_H):
        return False, f"GW{gw}: last attempt under {RETRY_H} h ago", gw
    if rated <= s.get("rated", -1):
        return False, f"GW{gw}: no new match data since the last early forecast", gw
    return True, f"GW{gw}: {len(done)} of {len(fx)} GW{gw - 1} matches played", gw


def has_final(gw):
    return any((DATA / "forecasts").glob(f"forecast_*_gw{gw:02d}_*.json"))


def label(path, gw):
    """Write into the forecast file which of the current gameweek's matches it has seen. Returns the block."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    fx = [f for f in json.loads((TU.SNAPS / doc["snapshot_utc"] / "fixtures.json").read_text(encoding="utf-8")) if f["event"] == gw - 1]
    # the ratings mark a fixture is_prediction until its result is in them (as gate G2 reads it)
    rt = pd.read_csv(DATA / "ratings_eval" / "fpl_team_fixture_ratings.csv", usecols=["season", "fixture", "is_prediction"])
    unrated = set(rt[(rt.season == doc["season"]) & rt.is_prediction.astype(str).eq("True")].fixture)
    done = {f["id"] for f in fx if played(f)}
    doc["early"] = {"gw": gw - 1, "matches": len(fx), "played": len(done), "no_detail": len(done & unrated)}
    path.write_text(json.dumps(doc, separators=(",", ":")), encoding="utf-8")
    return doc["early"]


def make(fh, gw):
    TU.data_steps(fh)
    # settings as in weekly_refresh.py, steps 4 to 6
    TU.run(fh, "analysis/17_build_asof_ratings.py", "--reuse-selection", "--horizon", 8, "--current-only")
    TU.run(fh, "analysis/01_build_scorer_assist_dataset.py")
    TU.run(fh, "analysis/06_build_minutes_dataset.py")
    TU.run(fh, "analysis/12_build_master.py")
    TU.run(fh, "analysis/49_forecast_v2.py", "odds", ok=range(-64, 256))      # if it fails, the newest saved odds are used
    before = set(OUT.glob("forecast_*.json"))
    TU.run(fh, "analysis/49_forecast_v2.py", "forecast", "--early")
    new = sorted(OUT.glob(f"forecast_*_gw{gw:02d}_*.json"), key=lambda p: p.stat().st_mtime)
    if not new or (new[-1] in before and "early" in json.loads(new[-1].read_text(encoding="utf-8"))):
        raise RuntimeError("49_forecast_v2.py wrote no early forecast")
    return new[-1], label(new[-1], gw)


def main():
    now = datetime.now(timezone.utc)
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    rated = TU.published()[1]
    due, why, gw = decide(now, fpl("bootstrap-static")["events"], fpl("fixtures"), has_final, rated, state)
    if gw is not None and live_model() == "v1":
        due, why = False, f"GW{gw}: v1 is live; early forecasts are made with v2 only"
    print(why)
    if "--check" in sys.argv:
        sys.exit(0 if due else 3)
    if gw is None or (not due and "--force" not in sys.argv):
        sys.exit(3)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    s = {**(state if state.get("gw") == gw else {}), "gw": gw, "last_attempt_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ")}
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(f"\n##### {s['last_attempt_utc']} {why}\n")
        fh.flush()
        try:
            path, e = make(fh, gw)
        except RuntimeError as err:
            fh.write(f"FAILED: {err}\n")
            print(f"failed: {err} (log {LOG})")
            STATE.write_text(json.dumps({**s, "last_rc": 1}, indent=1))
            sys.exit(1)
    STATE.write_text(json.dumps({**s, "last_rc": 0, "rated": rated, "file": path.name}, indent=1))
    print(f"early GW{gw} forecast written: {path.name}, {e['played']} of {e['matches']} GW{e['gw']} matches played, {e['no_detail']} without detailed data")


if __name__ == "__main__":
    main()
