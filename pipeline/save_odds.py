"""Saves the bookmakers' scorer and assist prices for the next gameweek, once, in the last 24 hours before its deadline.

  save_odds.py [--dry-run]      run hourly by the task "xFPL save odds" (register_save_odds.ps1)

Needed because prices cannot be fetched afterwards without a paid month. Raw responses go to data/raw/odds_api/player (git-ignored) and are
scored later by analysis/113_odds_record.py. After a save, player_odds.py turns them into data/forecasts/player_odds.json for the site's
Player props page (auto_refresh.py deploys it). No model reads them. Up to 20 of the 500 free monthly credits a
gameweek: each match is asked for once; one with no prices yet costs nothing and is tried again an hour later. player_odds.KEEP credits are
always left for the v3 and v4 runs.
"""
import json, re, subprocess, sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import player_odds as PO

ROOT = Path(__file__).resolve().parents[1]; KEPT, LOG = ROOT / "data/raw/odds_api/player", ROOT / "data/logs/save_odds.log"
STAMP = re.compile(r"(\d{8}T\d{6}Z)_(\d+)\.json")


def log(s):
    line = f"{datetime.now(timezone.utc):%Y-%m-%dT%H:%M:%SZ} {s}"; print(line)
    with open(LOG, "a", encoding="utf8") as f:
        f.write(line + "\n")


def main(dry):
    now = datetime.now(timezone.utc)
    snap = max(p for p in (ROOT / "data/raw/fpl_api").iterdir() if (p / "bootstrap.json").exists())      # newest FPL snapshot
    nxt = next((e for e in json.loads((snap / "bootstrap.json").read_text(encoding="utf8"))["events"] if PO.when(e["deadline_time"]) > now), None)
    if not nxt:
        return
    gw, deadline = nxt["id"], PO.when(nxt["deadline_time"])
    if not dry and deadline - now > timedelta(hours=24):
        return
    newest = max((ROOT / "data/forecasts").glob("forecast_*.json"), key=lambda p: p.stem.split("_")[-1]); fc = json.loads(newest.read_text(encoding="utf8"))
    names = {t["id"]: t["name"] for t in fc["teams"]}; fixtures = [f for f in fc["fixtures"] if f["gw"] == gw]
    start = (deadline - timedelta(hours=24)).strftime("%Y%m%dT%H%M%SZ")
    have = {int(m[2]) for p in KEPT.glob("*.json") for m in [STAMP.fullmatch(p.name)] if m and m[1] >= start}
    todo = [f for f in fixtures if f["id"] not in have]
    if dry:
        log(f"dry run: GW{gw}, deadline {nxt['deadline_time']}, asks from {start}, {len(todo)} of {len(fixtures)} matches to save"); return
    if not todo:
        return
    k = PO.key(); events, left = PO.ask(f"/sports/{PO.SPORT}/events", k); KEPT.mkdir(parents=True, exist_ok=True); done, none = 0, []
    for f in todo:
        e = next((e for e in events if PO.same_club(names[f["home"]], e["home_team"]) and PO.same_club(names[f["away"]], e["away_team"])
                  and abs((PO.when(e["commence_time"]) - PO.when(f["kickoff"])).total_seconds()) < 36 * 3600), None)
        if left < PO.KEEP:
            log(f"GW{gw}: stopping, {left} credits left"); break
        if e:
            j, left = PO.ask(f"/sports/{PO.SPORT}/events/{e['id']}/odds", k, regions="us", markets=",".join(PO.MARKETS), oddsFormat="decimal")
        if not e or not j.get("bookmakers"):
            none.append(f"{names[f['home']]} v {names[f['away']]}"); continue
        p = KEPT / f"{now:%Y%m%dT%H%M%SZ}_{f['id']}.json"; t = p.with_suffix(".tmp"); t.write_text(json.dumps(j), encoding="utf8"); t.replace(p); done += 1
    log(f"GW{gw}: saved {done} of {len(todo)} matches, {left} credits left" + (f"; no prices yet: {', '.join(none)}" if none else ""))
    if done:
        r = subprocess.run([sys.executable, str(ROOT / "pipeline/player_odds.py"), "--forecast", str(newest), "--gw", str(gw), "--saved", str(KEPT),
                            "--out", str(ROOT / "data/forecasts/player_odds.json")], capture_output=True, text=True, timeout=300)
        log((r.stdout.strip() or "no output").splitlines()[-1] if r.returncode == 0 else f"page file FAILED: {(r.stderr.strip() or r.stdout.strip())[-300:]}")


if __name__ == "__main__":
    try:
        main("--dry-run" in sys.argv)
    except (Exception, SystemExit) as e:      # PO.ask and PO.key stop with a message that never holds the key
        log(f"FAILED: {type(e).__name__} {e}"); sys.exit(1)
