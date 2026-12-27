#!/usr/bin/env python3
"""Mid-gameweek update of the predicted league table (site page /premier-league-predicted-table).

The weekly refresh rebuilds the table once a gameweek is over. This brings it up to date between refreshes: after
each matchday, when FPL marks more league matches finished than the published table counts, it
  1  takes a full FPL snapshot if the latest one predates a finished match (06), and rebuilds the FPL tables (08, 09)
  2  fills those matches from FPL-Core-Insights into the Understat cache (01c; a match Core-Insights has not
     published yet is left out of the ratings until a later run), merges, cleans, validates (02, 02b, 05: an EPL
     failure stops the run), rebuilds the match table and the fixture crosswalk (03, 10 --incremental)
  3  re-runs the season simulation and its export (analysis/38 --current, analysis/47)
These are the same steps, inputs and settings as the weekly refresh, which rebuilds every file again at the end of
the gameweek. It does not touch the points forecast, its gates, the track record or the archived forecasts.
Run by auto_refresh.py (which deploys the site afterwards and holds the lock); by hand:

    python pipeline/table_update.py --check   # report whether an update is due; exit 0 due, 3 not due
    python pipeline/table_update.py           # run it if due (exit 3 if not); --force runs it anyway
Exit codes: 0 updated, 3 nothing to do, 1 a step failed (the published table is left as it was).
"""
import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
LOG = DATA / "logs" / "table_update.log"
TABLE = DATA / "league_table" / "current_table.json"
STATE = DATA / "logs" / "table_update_state.json"
RETRY_H = 2
SNAPS = DATA / "raw" / "fpl_api"
ENV = {"XFPL_RATINGS": str(DATA / "ratings_eval"), "PYTHONUTF8": "1"}
HEADERS = {"User-Agent": "Mozilla/5.0 (research; xFPL project)"}


def fpl_finished():
    """Ids of league fixtures FPL marks finished or finished_provisional (FPL sets `finished` only once the whole
    gameweek is confirmed), from the live API."""
    fx = requests.get("https://fantasy.premierleague.com/api/fixtures/", headers=HEADERS, timeout=30).json()
    return {int(x["id"]) for x in fx if x.get("finished") or x.get("finished_provisional")}


def published():
    """(matches counted, matches in the ratings) of the table the site has, or (0, 0)."""
    if not TABLE.exists():
        return 0, 0
    m = json.loads(TABLE.read_text())["meta"]
    return int(m.get("matches_played", 0)), int(m.get("matches_rated", m.get("matches_played", 0)))


def status():
    """(due, why, n_finished). Due when FPL has finished a match since the last attempt; otherwise, at most every
    RETRY_H hours, when the table counts results the ratings have not seen (Core-Insights was behind) or the
    last attempt failed."""
    done = fpl_finished()
    played, rated = published()
    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    last = st.get("last_attempt_utc")
    age_h = (datetime.now(timezone.utc) - datetime.fromisoformat(last.replace("Z", "+00:00"))).total_seconds() / 3600 \
        if last else 1e9
    if len(done) > max(played, st.get("finished_at_attempt", 0)):
        return True, f"FPL has {len(done)} finished matches, the table counts {played}", len(done)
    lagging = rated < played or (st.get("last_rc", 0) != 0 and len(done) > played)
    if lagging and age_h >= RETRY_H:
        return True, f"retry: table counts {played} results, ratings {rated}, last rc {st.get('last_rc', 0)}", len(done)
    return False, (f"not due: table counts {played} results, ratings {rated}, FPL finished {len(done)}"
                   + (f"; retry in {RETRY_H - age_h:.1f} h" if lagging else "")), len(done)


def snapshot_needed(done):
    """True when the latest full snapshot does not have every finished match as finished (its player rows)."""
    full = sorted(p for p in SNAPS.iterdir() if (p / "element_summaries.json.gz").exists() and (p / "fixtures.json").exists())
    if not full:
        return True
    have = {int(x["id"]) for x in json.loads((full[-1] / "fixtures.json").read_text())
            if x.get("finished") or x.get("finished_provisional")}
    return not done <= have


def run(fh, script, *args, ok=(0,)):
    t0 = time.time()
    fh.write(f"\n=== {script} {' '.join(map(str, args))}\n")
    fh.flush()
    rc = subprocess.run([sys.executable, str(ROOT / script), *map(str, args)], cwd=ROOT, stdout=fh,
                        stderr=subprocess.STDOUT, env={**os.environ, **ENV}).returncode
    fh.write(f"--- rc={rc} in {time.time() - t0:.0f}s\n")
    fh.flush()
    if rc not in ok:
        raise RuntimeError(f"{script} exited with {rc}")
    return rc


def data_steps(fh):
    """New results into the FPL tables, the match table and the crosswalk (also used by early_forecast.py)."""
    if snapshot_needed(fpl_finished()):
        run(fh, "pipeline/06_fetch_fpl_live.py")
    run(fh, "pipeline/08_build_fpl_tables.py")
    run(fh, "pipeline/09_validate_fpl.py")
    # rc 1: some finished match is not in Core-Insights yet; the rest are filled and the table counts it anyway
    run(fh, "pipeline/01c_fill_from_core_insights.py", "--provisional", ok=(0, 1))
    run(fh, "pipeline/02_merge_understat.py")
    run(fh, "pipeline/02b_clean_understat.py")
    if run(fh, "pipeline/05_validate_data.py", ok=(0, 1)):
        qc = (ROOT / "docs" / "DATA_QC.md").read_text(encoding="utf-8").splitlines()
        if any("**FAIL**" in ln and "EPL" in ln for ln in qc):
            raise RuntimeError("Understat QC failed for the EPL")
    run(fh, "pipeline/03_build_matches.py", "--source", "merged")
    run(fh, "pipeline/10_crosswalk_fpl_understat.py", "--incremental")


def update(fh):
    data_steps(fh)
    # settings as in weekly_refresh.py
    run(fh, "analysis/38_league_table.py", "--current", "--sigma", "0.15", "--sims", 10000)
    run(fh, "analysis/47_export_league_table.py")


def main():
    due, why, n_done = status()
    print(why)
    if "--check" in sys.argv:
        sys.exit(0 if due else 3)
    if not due and "--force" not in sys.argv:
        sys.exit(3)
    LOG.parent.mkdir(parents=True, exist_ok=True)
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    rc = 0
    with open(LOG, "a", encoding="utf-8") as fh:
        fh.write(f"\n##### {now} {why}\n")
        try:
            update(fh)
        except RuntimeError as e:
            fh.write(f"FAILED: {e}\n")
            print(f"failed: {e} (log {LOG})")
            rc = 1
    STATE.write_text(json.dumps({"last_attempt_utc": now, "last_rc": rc, "finished_at_attempt": n_done}, indent=1))
    if rc:
        sys.exit(rc)
    played, rated = published()
    print(f"table updated: {played} matches counted, {rated} in the ratings")


if __name__ == "__main__":
    main()
