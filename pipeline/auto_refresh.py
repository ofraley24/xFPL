#!/usr/bin/env python3
"""Run the weekly refresh as soon as the sources have the finished gameweek (Windows Task Scheduler, every 10 minutes).

Each check reads FPL's gameweek list (one request, nothing saved). The refresh runs when
  * every match of the gameweek before the next deadline is FINISHED by FPL (match over and its bonus confirmed:
    the points on the FPL site are in), and no successful refresh has been recorded for that deadline yet. FPL
    sets the gameweek's own `finished` flag hours later, after ranks are updated, so waiting for it delayed the
    site by most of a day; either signal counts; or
  * FPL has since marked it DATA_CHECKED (final stats) and the successful refresh ran before that: one more
    run picks up FPL's late corrections for the track record;
  * and the deadline is at least an hour away (decision time is the deadline; the forecast gates also refuse it),
  * and no failed attempt in the last 30 minutes (each attempt takes a full FPL snapshot).
While a match is filled from FPL's own xG (01c, stand-ins), it checks every hour whether the real shot data is out, logs the answer, and if so
refreshes again when the deadline is more than 8 hours away; the forecast on the site is only remade if it is still the draft.
It then runs pipeline/weekly_refresh.py --fresh-snapshot. If a source lags (e.g. Understat has not posted the
last match), the forecast gates fail, nothing is published, and the next check tries again. On success the
deadline is recorded in data/logs/auto_refresh_state.json, the newest forecast is copied into the website
(../xfpl-web, if present) and deployed to Cloudflare Pages (`npm run deploy`; the site is public; a failed deploy
is logged and does not fail the refresh), the working set is uploaded to R2 for the cloud runner (cloud_state.py push;
retried hourly on failure, docs/CLOUD_RUN.md), and a desktop notification is shown.
A failed deploy is recorded as `deploy_pending` in the state file and retried at later checks (at most every
30 minutes) until one succeeds or a new refresh deploys; on 2026-11-20 a passing network error at Cloudflare's
login server left the site on GW9 for a week because nothing retried.
Between refreshes, once this deadline's forecast is done and until 15 minutes before the deadline, every check
also runs the flags refresh (analysis/37_flags_refresh.py): when a newer FPL snapshot (08:00 and 20:00 on the
laptop, plus the cloud collector's) shows changed injury flags, chance of playing or news, it re-applies the
availability step to the forecast, writes data/forecasts/flags_*.json and the site is redeployed. It never changes
the archived forecast the track record scores.
While a gameweek is in progress, every check also runs the mid-gameweek table update (pipeline/table_update.py):
after each matchday it rebuilds the predicted league table from FPL's results and Core-Insights' match data and the
site is redeployed. It never touches the forecast.
The morning after each matchday, until the next deadline has its forecast, it also makes an early forecast of the next
gameweeks (pipeline/early_forecast.py), kept apart in data/forecasts_early, and the site is redeployed.
When the betting odds shown on the site have changed (pipeline/save_odds.py writes data/forecasts/player_odds.json about a day before the
deadline), the site is redeployed; only once its sync-data.mjs copies that file.
Before each deploy (refresh or flags refresh) the Onside benchmark CSV for the deadline is rewritten from the forecast
the site will show (pipeline/export_onside_csv.py -> data/onside/); a failure is logged and changes nothing else.
Options: --dry-run (report the decision only), --force (run even if already done for this deadline).
"""
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import requests

IS_WIN = sys.platform == "win32"
if IS_WIN:
    import msvcrt
else:
    import fcntl

ROOT = Path(__file__).resolve().parent.parent
LOGS = ROOT / "data" / "logs"
STATE = LOGS / "auto_refresh_state.json"
WEB = ROOT.parent / "xfpl-web"
# Task Scheduler / launchd run with a thin PATH, so also look in the usual install folders.
NODE_DIRS = (
    [r"C:\Program Files\nodejs", os.path.expandvars(r"%APPDATA%\npm")] if IS_WIN else ["/usr/local/bin", "/opt/homebrew/bin"]
)


def tool(name):
    """Full path of a node tool (node, npm, npx); .cmd shims on Windows. None if not found."""
    return shutil.which(name, path=os.pathsep.join(NODE_DIRS + [os.environ.get("PATH", "")]))


def lock_file(fh):
    """Exclusive non-blocking lock; raises OSError if another run holds it."""
    if IS_WIN:
        fh.write("x")
        fh.flush()
        fh.seek(0)
        msvcrt.locking(fh.fileno(), msvcrt.LK_NBLCK, 1)
    else:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)


def log(msg):
    LOGS.mkdir(parents=True, exist_ok=True)
    line = f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ} {msg}"
    print(line, flush=True)
    with open(LOGS / "auto_refresh.log", "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def deploy():
    """Copy the newest forecast into the website and deploy it. Returns npm's exit code (None: no website)."""
    if not WEB.exists():
        return None
    node, npm = tool("node"), tool("npm")
    if not node or not npm:
        log("deploy: node/npm not found on PATH or in the usual install folders")
        return 127
    env = {**os.environ, "PATH": os.pathsep.join(NODE_DIRS + [os.environ.get("PATH", "")])}
    subprocess.run([node, "scripts/sync-data.mjs"], cwd=WEB, env=env, check=False)
    with open(LOGS / "deploy.log", "a", encoding="utf-8") as fh:
        return subprocess.run([npm, "run", "deploy"], cwd=WEB, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode


def flags_refresh():
    """Re-apply newer FPL flags to this deadline's forecast (analysis/37_flags_refresh.py). Returns its exit code:
    0 written, 3 nothing to do, else failed."""
    with open(LOGS / "flags_refresh.log", "a", encoding="utf-8") as fh:
        fh.write(f"\n=== {datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ}\n")
        fh.flush()
        try:
            return subprocess.run([sys.executable, str(ROOT / "analysis" / "37_flags_refresh.py")], cwd=ROOT,
                                  stdout=fh, stderr=subprocess.STDOUT, timeout=900,
                                  env={**os.environ, "PYTHONUTF8": "1"}).returncode
        except subprocess.TimeoutExpired:
            fh.write("timed out\n")
            return 124


def table_update():
    """Mid-gameweek predicted league table (pipeline/table_update.py). Returns its exit code: 0 updated, 3 nothing
    to do, else failed."""
    try:
        r = subprocess.run([sys.executable, str(ROOT / "pipeline" / "table_update.py")], cwd=ROOT, capture_output=True,
                           text=True, timeout=1800, env={**os.environ, "PYTHONUTF8": "1"})
        if r.returncode != 3:
            log(f"table update: {(r.stdout.strip() or r.stderr.strip())[-300:]}")
        return r.returncode
    except subprocess.TimeoutExpired:
        log("table update timed out")
        return 124


def early_forecast():
    """Early forecast from the matches played so far (pipeline/early_forecast.py). Returns its exit code: 0 written, 3 nothing
    to do, else failed."""
    try:
        r = subprocess.run([sys.executable, str(ROOT / "pipeline" / "early_forecast.py")], cwd=ROOT, capture_output=True,
                           text=True, timeout=3600, env={**os.environ, "PYTHONUTF8": "1"})
        if r.returncode != 3:
            log(f"early forecast: {(r.stdout.strip() or r.stderr.strip())[-300:]}")
        return r.returncode
    except subprocess.TimeoutExpired:
        log("early forecast timed out")
        return 124


def odds_changed():
    """The site shows the betting odds (its sync-data.mjs copies them) and its copy is not the newest."""
    try:
        new, sync = ROOT / "data" / "forecasts" / "player_odds.json", WEB / "scripts" / "sync-data.mjs"
        if not new.exists() or not sync.exists() or new.name not in sync.read_text(encoding="utf-8"):
            return False
        old = WEB / "public" / "data" / new.name
        return not old.exists() or old.read_bytes() != new.read_bytes()
    except OSError as e:
        log(f"odds check failed: {e}")
        return False


def standin_in_use():
    """FPL fixtures filled from FPL's own xG because Core-Insights has no shots for them yet (01c)."""
    try:
        f = max((ROOT / "data" / "raw" / "understat_api" / "EPL").glob("*/core_insights_fill.json"), key=lambda p: p.parent.name)
        return sorted(v["fpl_fixture"] for v in json.loads(f.read_text()).values() if v.get("standin"))
    except (OSError, ValueError):
        return []


def standin_check(state, now):
    """Hourly while a stand-in is in use: can it be replaced by the real shot data now? Logs what it finds; never raises."""
    last = state.get("standin_check_utc")
    if last and now - datetime.fromisoformat(last.replace("Z", "+00:00")) < timedelta(minutes=55) or not (use := standin_in_use()):
        return False
    state["standin_check_utc"] = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    STATE.write_text(json.dumps(state, indent=1))
    try:
        r = subprocess.run([sys.executable, str(ROOT / "pipeline" / "01c_fill_from_core_insights.py"), "--standin-ready"], cwd=ROOT,
                           capture_output=True, text=True, timeout=300, env={**os.environ, "PYTHONUTF8": "1"})
        what = (r.stdout.strip().splitlines() or ["no answer"])[-1] if r.returncode in (0, 3) else f"check failed (rc={r.returncode}): {r.stderr.strip()[-200:]}"
        log(f"stand-in check, fixtures {use} on FPL's xG: {what}")
        return r.returncode == 0
    except Exception as e:  # noqa: BLE001
        log(f"stand-in check failed: {e}")
        return False


def onside_export():
    """Write this deadline's Onside benchmark CSV (pipeline/export_onside_csv.py). Never fails the run."""
    try:
        r = subprocess.run([sys.executable, str(ROOT / "pipeline" / "export_onside_csv.py")], cwd=ROOT,
                           capture_output=True, text=True, timeout=120, env={**os.environ, "PYTHONUTF8": "1"})
        log((r.stdout.strip() or r.stderr.strip()[-300:]) if r.returncode == 0
            else f"onside export failed (rc={r.returncode}): {r.stderr.strip()[-300:]}")
    except Exception as e:  # noqa: BLE001
        log(f"onside export failed: {e}")


def push_state():
    """Upload the working set to R2 for the cloud runner (pipeline/cloud_state.py push). Returns its exit code."""
    with open(LOGS / "cloud_state.log", "a", encoding="utf-8") as fh:
        fh.write(f"\n=== {datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ} push\n")
        fh.flush()
        try:
            return subprocess.run([sys.executable, str(ROOT / "pipeline" / "cloud_state.py"), "push"], cwd=ROOT,
                                  stdout=fh, stderr=subprocess.STDOUT, timeout=3600).returncode
        except subprocess.TimeoutExpired:
            fh.write("timed out\n")
            return 124


def record_push(state, rc, now):
    state["last_push_attempt_utc"] = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    state["push_pending"] = rc != 0


def record_deploy(state, rc, deadline, now):
    state["last_deploy_attempt_utc"] = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    state["deploy_pending"] = None if rc in (0, None) else deadline


def notify(title, text):
    """Best-effort desktop notification (never raises)."""
    try:
        if IS_WIN:
            ps = ("Add-Type -AssemblyName System.Windows.Forms; $n = New-Object System.Windows.Forms.NotifyIcon; "
                  "$n.Icon = [System.Drawing.SystemIcons]::Information; $n.Visible = $true; "
                  f"$n.ShowBalloonTip(8000, '{title}', '{text}', 'Info'); Start-Sleep -Seconds 9; $n.Dispose()")
            subprocess.Popen(["powershell", "-NoProfile", "-WindowStyle", "Hidden", "-Command", ps])
        elif sys.platform == "darwin":
            subprocess.run(["osascript", "-e", f'display notification "{text}" with title "{title}"'], check=False)
    except Exception as e:  # a notification must never fail a refresh
        log(f"notify failed: {e}")


def main():
    dry, force = "--dry-run" in sys.argv, "--force" in sys.argv
    LOGS.mkdir(parents=True, exist_ok=True)
    lock = open(LOGS / "auto_refresh.lock", "w")
    try:
        lock_file(lock)
    except OSError:
        log("another refresh is running; skipping")
        return
    # snapshots the cloud collector took while this laptop was off (github.com/ofraley24/xfpl-snapshots)
    try:
        import pull_cloud_snapshots
        n_cloud = pull_cloud_snapshots.main()
        if n_cloud:
            log(f"restored {n_cloud} snapshot(s) from the cloud collector")
    except Exception as e:   # the refresh must not depend on it
        log(f"cloud snapshots unavailable: {e}")
    headers = {"User-Agent": "Mozilla/5.0 (research; xFPL project)"}
    boot = requests.get("https://fantasy.premierleague.com/api/bootstrap-static/", headers=headers, timeout=30).json()
    now = datetime.now(timezone.utc)
    events = sorted(boot["events"], key=lambda e: e["id"])
    upcoming = [e for e in events if datetime.fromisoformat(e["deadline_time"].replace("Z", "+00:00")) > now]
    if not upcoming:
        log("no upcoming deadline (season over)")
        return
    nxt = upcoming[0]
    deadline = datetime.fromisoformat(nxt["deadline_time"].replace("Z", "+00:00"))
    prev = next((e for e in events if e["id"] == nxt["id"] - 1), None)
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    done_for = state.get("done_deadline") == nxt["deadline_time"]
    checked = prev is None or bool(prev["data_checked"])
    # done = a successful run that already saw FPL's final (data_checked) points for this deadline
    done = done_for and (state.get("done_stage") == "checked" or not checked)
    if not dry and standin_check(state, now) and done:      # not done: the refresh that is due tries the real data itself
        tried = state.get("standin_attempt_utc")
        if deadline - now <= timedelta(hours=8):
            log("real shot data is out, but the deadline is under 8 hours away: the next gameweek's data steps will use it")
        elif tried is None or now - datetime.fromisoformat(tried.replace("Z", "+00:00")) >= timedelta(hours=2):
            state["standin_attempt_utc"] = now.strftime("%Y-%m-%dT%H:%M:%SZ")
            log("real shot data is out: refreshing again to replace the stand-in")
            done = False
    matches_done = False
    if prev is not None and not prev["finished"]:
        fixtures = requests.get(f"https://fantasy.premierleague.com/api/fixtures/?event={prev['id']}",
                                headers=headers, timeout=30).json()
        matches_done = bool(fixtures) and all(f["finished"] for f in fixtures)
    ready = prev is None or bool(prev["finished"]) or matches_done
    time_ok = deadline - now > timedelta(hours=1)
    last = state.get("last_attempt_utc")
    backoff = (state.get("last_rc", 0) != 0 and last is not None and
               now - datetime.fromisoformat(last.replace("Z", "+00:00")) < timedelta(minutes=30))
    why = (f"next GW{nxt['id']} deadline {nxt['deadline_time']}; previous GW finished={prev and prev['finished']} "
           f"all matches finished={prev is not None and (prev['finished'] or matches_done)} "
           f"data_checked={prev and prev['data_checked']}; already done={done}" + ("; waiting after a failed attempt" if backoff else ""))
    if not ready or not time_ok or (done and not force) or (backoff and not force):
        log(f"waiting: {why}")
        if done_for and not dry and deadline - now > timedelta(minutes=15):
            rc_f = flags_refresh()
            if rc_f == 0:
                onside_export()
                rc_d = deploy()
                record_deploy(state, rc_d, nxt["deadline_time"], now)
                log(f"flags refresh: newer FPL flags applied to the GW{nxt['id']} forecast; deploy rc={rc_d} "
                    "(logs data/logs/flags_refresh.log, deploy.log)")
                STATE.write_text(json.dumps(state, indent=1))
            elif rc_f != 3:
                log(f"flags refresh failed (rc={rc_f}); the site keeps the previous flags (log data/logs/flags_refresh.log)")
        if not ready and not dry:
            rc_t = table_update()
            if rc_t == 0:
                rc_d = deploy()
                record_deploy(state, rc_d, nxt["deadline_time"], now)
                log(f"table update: predicted league table rebuilt mid-gameweek; deploy rc={rc_d} "
                    "(logs data/logs/table_update.log, deploy.log)")
                STATE.write_text(json.dumps(state, indent=1))
            elif rc_t != 3:
                log(f"table update failed (rc={rc_t}); the site keeps the previous table, retried in 2 h "
                    "(log data/logs/table_update.log)")
        if not done_for and not dry and early_forecast() == 0:
            rc_d = deploy()
            record_deploy(state, rc_d, nxt["deadline_time"], now)
            log(f"early forecast for GW{nxt['id']} on the site; deploy rc={rc_d} (logs data/logs/early_forecast.log, deploy.log)")
            STATE.write_text(json.dumps(state, indent=1))
        if not dry and odds_changed():
            rc_d = deploy()
            record_deploy(state, rc_d, nxt["deadline_time"], now)
            log(f"betting odds: newer prices on the site; deploy rc={rc_d} (logs data/logs/save_odds.log, deploy.log)")
            STATE.write_text(json.dumps(state, indent=1))
        pending = state.get("deploy_pending")
        last_d = state.get("last_deploy_attempt_utc")
        if pending and not dry and (last_d is None or now - datetime.fromisoformat(last_d.replace("Z", "+00:00"))
                                    >= timedelta(minutes=30)):
            rc_d = deploy()
            record_deploy(state, rc_d, pending, now)
            log(f"deploy retry for the {pending} forecast: rc={rc_d} (log data/logs/deploy.log)")
            if rc_d == 0:
                notify("xFPL", "Site deployed (retry after a failed deploy)")
            STATE.write_text(json.dumps(state, indent=1))
        last_p = state.get("last_push_attempt_utc")
        if state.get("push_pending") and not dry and (last_p is None or now - datetime.fromisoformat(
                last_p.replace("Z", "+00:00")) >= timedelta(minutes=60)):
            rc_p = push_state()
            record_push(state, rc_p, now)
            log(f"cloud state push retry: rc={rc_p} (log data/logs/cloud_state.log)")
            STATE.write_text(json.dumps(state, indent=1))
        return
    log(f"RUN: {why}")
    if dry:
        return
    rc = subprocess.run([sys.executable, str(ROOT / "pipeline" / "weekly_refresh.py"), "--fresh-snapshot"], cwd=ROOT).returncode
    state.update({"last_attempt_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "last_rc": rc})
    if rc == 0:
        state["done_deadline"] = nxt["deadline_time"]
        state["done_stage"] = "checked" if checked else "finished"
        onside_export()
        deploy_rc = deploy()
        record_deploy(state, deploy_rc, nxt["deadline_time"], now)
        if deploy_rc is not None:
            log(f"deploy rc={deploy_rc} (log data/logs/deploy.log)" + ("" if deploy_rc == 0 else "; retried at later checks"))
        # the cloud runner's copy of the working set (docs/CLOUD_RUN.md); never fails the refresh, retried hourly
        STATE.write_text(json.dumps(state, indent=1))   # the bundle carries the updated state file
        rc_p = push_state()
        record_push(state, rc_p, datetime.now(timezone.utc))
        log(f"cloud state push rc={rc_p} (log data/logs/cloud_state.log)" + ("" if rc_p == 0 else "; retried hourly"))
        log(f"done: forecast for GW{nxt['id']} written")
        notify("xFPL", f"GW{nxt['id']} forecast is ready" + ("" if deploy_rc in (0, None)
                                                              else "; site deploy failed, retrying every 30 min"))
    else:
        log(f"refresh failed (rc={rc}); will retry at the next check")
        if state.get("notified_fail") != nxt["deadline_time"]:
            notify("xFPL", f"GW{nxt['id']} refresh not ready yet (rc={rc}); retrying every 30 min")
            state["notified_fail"] = nxt["deadline_time"]
    STATE.write_text(json.dumps(state, indent=1))


if __name__ == "__main__":
    main()
