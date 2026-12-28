#!/usr/bin/env python3
"""Weekly refresh before a deadline: new results in, features rebuilt, forecast out. No model is refitted
(each season's model is fitted once, from earlier seasons; analysis/13_xp_model.py).

    python pipeline/weekly_refresh.py              # incremental (default), ~10 min
    python pipeline/weekly_refresh.py --full       # full crosswalk and ratings rebuild (reference check)
    python pipeline/weekly_refresh.py --no-fetch   # reuse the local Understat cache and FPL snapshots
    python pipeline/weekly_refresh.py --no-fetch --core-insights   # ... and fill Understat gaps from Core-Insights
    python pipeline/weekly_refresh.py --fresh-snapshot   # always take a new full FPL snapshot (auto_refresh.py)
    python pipeline/weekly_refresh.py --no-elite   # skip the top-10k/100k ownership step (7)

Steps (each timed; log in data/logs/weekly_refresh_<UTC>.log):
  1  FPL snapshot: reuse the latest full snapshot if it is under 12 h old, else take a new one (~5 min)
  2  FPL tables from the latest full snapshot + validation (any failure stops the run)
  3  Understat: fetch the current season (only matches not yet cached), merge, clean, validate.
     If the fetch fails (Understat offline since November 2026), EPL matches FPL marks finished but Understat
     has not published are filled from FPL-Core-Insights in Understat's format (01c_fill_from_core_insights.py,
     docs/CORE_INSIGHTS_QC.md); the fill stops the run if a finished match is in neither source.
     --no-fetch --core-insights fills from the local caches.
     A failed check stops the run only if it concerns the EPL (other leagues feed player history only)
  4  match table, crosswalk (--incremental: only fixtures not yet matched), team ratings for the current
     season only (17 --current-only; earlier seasons are rated from their own deadline snapshots)
  5  features: scorer dataset (01), minutes (06), master (12)
  6  track record of finished forecasts (29), forecast (26: writes nothing unless every gate passes), stats sheet (27).
     When pipeline/live_model.txt says v2 for the next deadline, the forecast is 49_forecast_v2.py --live instead, after fetching past-match odds
     (v4 starts from v2 too: v3_review.py replaces it near the deadline, and a later refresh leaves a published v4 forecast alone)
     (a failed fetch is logged; 49 then uses the newest saved odds, or its model without odds if they are too old)
  7  optional, after the forecast: top-10k/100k ownership and EO for the gameweek whose deadline passed last
     (12_fetch_elite_ownership.py, docs/ELITE_OWNERSHIP.md). ~16k requests at 5/s, about an hour the first time
     for a gameweek, seconds once cached; capped at --elite-minutes (default 100) and resumed by the next run.
     Its exit code is logged and never fails the refresh
Incremental steps were checked against the full rebuild on 2026-10-14 (identical files); run --full now and
then to keep that true.
"""
import json
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from live_model import live_model, setting, v4_on_site

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
PY = sys.executable
ENV = {"XFPL_RATINGS": str(DATA / "ratings_eval")}


class Runner:
    def __init__(self):
        (DATA / "logs").mkdir(parents=True, exist_ok=True)
        self.log = DATA / "logs" / f"weekly_refresh_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.log"
        self.times = []

    def run(self, script, *args, ok_codes=(0,)):
        import os
        cmd = [PY, str(ROOT / script), *map(str, args)]
        t0 = time.time()
        with open(self.log, "a") as fh:
            fh.write(f"\n=== {' '.join(cmd[1:])}\n")
            fh.flush()
            rc = subprocess.run(cmd, cwd=ROOT, stdout=fh, stderr=subprocess.STDOUT, env={**os.environ, **ENV}).returncode
        dt = time.time() - t0
        self.times.append((script + (" " + " ".join(map(str, args)) if args else ""), dt, rc))
        print(f"{dt:6.0f}s  rc={rc}  {script} {' '.join(map(str, args))}", flush=True)
        if rc not in ok_codes:
            self.fail(f"{script} exited with {rc}")
        return rc

    def fail(self, why):
        print(f"\nSTOPPED: {why}\nlog: {self.log}")
        sys.exit(1)


def latest_full_snapshot_age_h():
    snaps = sorted(p for p in (DATA / "raw" / "fpl_api").iterdir() if (p / "element_summaries.json.gz").exists())
    if not snaps:
        return None
    t = datetime.strptime(snaps[-1].name, "%Y%m%dT%H%M%SZ").replace(tzinfo=timezone.utc)
    return (datetime.now(timezone.utc) - t).total_seconds() / 3600


def current_season_year():
    snaps = sorted(p for p in (DATA / "raw" / "fpl_api").iterdir() if (p / "bootstrap.json").exists())
    url = json.load(open(snaps[-1] / "bootstrap.json"))["game_config"]["settings"]["static_content_url"]
    return re.search(r"/(\d{4})_\d{2}/", url).group(1)


def main():
    full = "--full" in sys.argv
    fetch = "--no-fetch" not in sys.argv
    setting()                     # a bad live_model.txt stops the run before anything is rebuilt
    r = Runner()
    t0 = time.time()
    print(f"weekly refresh ({'full' if full else 'incremental'}); log {r.log}")

    age = latest_full_snapshot_age_h()
    if fetch and ("--fresh-snapshot" in sys.argv or age is None or age > 12):
        r.run("pipeline/06_fetch_fpl_live.py")
    else:
        print(f"       reusing latest full FPL snapshot ({age:.1f} h old)")

    # FPL tables first: they need no Understat data, and the Core-Insights fill reads them
    r.run("pipeline/08_build_fpl_tables.py")
    r.run("pipeline/09_validate_fpl.py")

    if fetch:
        if r.run("pipeline/01_fetch_understat.py", "--seasons", current_season_year(), ok_codes=range(-64, 256)):
            print("       Understat fetch failed: filling unpublished EPL matches from FPL-Core-Insights")
            r.run("pipeline/01c_fill_from_core_insights.py")
    elif "--core-insights" in sys.argv:
        r.run("pipeline/01c_fill_from_core_insights.py")
    r.run("pipeline/02_merge_understat.py")
    r.run("pipeline/02b_clean_understat.py")
    if r.run("pipeline/05_validate_data.py", ok_codes=(0, 1)):
        fails = [ln for ln in (ROOT / "docs" / "DATA_QC.md").read_text().splitlines() if "**FAIL**" in ln]
        epl = [ln for ln in fails if "EPL" in ln]
        for ln in fails:
            print("       Understat QC:", ln.strip("| ")[:110])
        if epl:
            r.fail("Understat QC failed for the EPL")

    r.run("pipeline/03_build_matches.py", "--source", "merged")
    r.run("pipeline/10_crosswalk_fpl_understat.py", *([] if full else ["--incremental"]))
    r.run("analysis/17_build_asof_ratings.py", "--reuse-selection", "--horizon", 8, *([] if full else ["--current-only"]))

    r.run("analysis/01_build_scorer_assist_dataset.py")
    r.run("analysis/06_build_minutes_dataset.py")
    r.run("analysis/12_build_master.py")

    r.run("analysis/29_track_record.py")   # score forecasts whose gameweek has finished
    model = live_model()                   # for the next deadline in the newest snapshot
    print(f"        model {model}", flush=True)
    if model == "v4" and (on_site := v4_on_site()):
        print(f"       forecast step skipped: v4 is already published for this deadline ({on_site})")
    elif model in ("v2", "v4"):
        if fetch and r.run("analysis/49_forecast_v2.py", "odds", ok_codes=range(-64, 256)):
            print("       odds fetch failed: the forecast uses the newest saved odds, or the model without odds if too old")
        r.run("analysis/49_forecast_v2.py", "forecast", "--live")
    else:
        r.run("analysis/26_forecast.py")
    r.run("analysis/27_export_stats.py")
    # the method pages' evidence: the season to date, scored with the saved live model (no refit). Not critical:
    # a failure is logged and the refresh carries on, so the forecast is still deployed.
    y = int(current_season_year())
    if r.run("analysis/36_score_season_to_date.py", "--season", f"{y}-{(y + 1) % 100:02d}", ok_codes=range(-64, 256)) == 0:
        r.run("analysis/28_export_evidence.py", ok_codes=range(-64, 256))
    else:
        print("       season-to-date scoring failed: evidence.json left as it was")
    # predicted league table (site page /premier-league-predicted-table). Not critical, as above. sigma 0.15 is the
    # rating noise chosen on 2015-19 in the season backtest (38 --backtest); the export reads the backtest at that value.
    if r.run("analysis/38_league_table.py", "--current", "--sigma", "0.15", "--sims", 10000, ok_codes=range(-64, 256)) == 0:
        r.run("analysis/47_export_league_table.py", ok_codes=range(-64, 256))
    else:
        print("       league-table simulation failed: league_table.json left as it was")
    # goals and assists against the betting odds (site page Track record). Not critical, and it buys nothing: gameweeks
    # without saved prices are left out. The cloud runner has no saved prices, so there it exits 1.
    if r.run("analysis/113_odds_record.py", ok_codes=range(-64, 256)):
        print("       record against the odds failed: odds_record.json left as it was")
    if fetch and "--no-elite" not in sys.argv:
        mins = next((sys.argv[i + 1] for i, x in enumerate(sys.argv[:-1]) if x == "--elite-minutes"), "100")
        r.run("pipeline/12_fetch_elite_ownership.py", "--max-minutes", mins, ok_codes=range(-64, 256))
    print(f"\ndone in {(time.time() - t0) / 60:.1f} min; log {r.log}")


if __name__ == "__main__":
    main()
