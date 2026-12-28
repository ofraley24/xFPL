#!/usr/bin/env python3
"""Put a finished v4 forecast on the site: data/forecasts_v4 -> data/forecasts, then deploy. Called by v3_review.py when
pipeline/live_model.txt says v4 for the next deadline (docs/MODEL_V4.md).

    python pipeline/publish_v4.py <gameweek> <snapshot> [--dry-run]     # by hand; the same checks apply

Nothing is copied unless v4 is live for that deadline, the deadline is at least 10 minutes away, every gate in the file passed, and the
site has no newer forecast or flags file. An archived forecast is never overwritten. It holds auto_refresh.py's lock, so the
two never deploy at once; a failed deploy is recorded in its state file and retried by it every 30 minutes.
It does not upload the cloud bundle: the cloud shadow run replays v2, so a bundle whose newest forecast is v4's would be reported as
DIFFERENT. The next refresh's upload carries the file.
"""
import json
import os
import shutil
import sys
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
import auto_refresh as A  # noqa: E402
from live_model import live_model  # noqa: E402

SRC, DST = ROOT / "data" / "forecasts_v4", ROOT / "data" / "forecasts"
WAIT_MIN = 20                      # for a refresh that is already working


def problem(gw, snap, now):
    """Why this forecast must not be published, or None; and its file stem and document."""
    hits = sorted(SRC.glob(f"forecast_*_gw{gw:02d}_{snap}.json"))
    if len(hits) != 1 or not hits[0].with_suffix(".parquet").exists():
        return f"no complete v4 forecast for GW{gw} from {snap}", None, None
    stem, doc = hits[0].stem, json.loads(hits[0].read_text(encoding="utf-8"))
    deadline = datetime.fromisoformat(doc["deadline_utc"].replace("Z", "+00:00"))
    failed = [g["name"] for g in doc["gates"] if not g["pass"]]
    key = stem[len("forecast_"):-len(snap) - 1]                   # 2026-27_gw20
    newer = [p.name for kind in ("forecast", "flags") for p in DST.glob(f"{kind}_{key}_*.json") if p.stem.split("_")[-1] > snap]
    why = (f"{stem} was made by {doc['model']['tag']}, not v4" if not doc["model"]["tag"].startswith("v4") else
           f"the file is for GW{doc['deadline_gw']}" if doc["deadline_gw"] != gw else
           f"live_model.txt says {live_model(doc['deadline_utc'])} for this deadline" if live_model(doc["deadline_utc"]) != "v4" else
           f"gates failed: {failed}" if failed or not doc["gates"] else
           f"the deadline is less than 10 minutes away or has passed ({doc['deadline_utc']})" if deadline - now < timedelta(minutes=10) else
           f"the site already has newer files: {newer}" if newer else None)
    here = DST / f"{stem}.json"
    if why is None and here.exists() and here.read_bytes() != hits[0].read_bytes():
        why = f"{here.name} is an archived forecast of another model from the same snapshot"
    return why, stem, doc


def publish(gw, snap, dry=False):
    """(True, what was done) or (False, why not)."""
    with open(A.LOGS / "auto_refresh.lock", "a") as lock:
        for i in range(WAIT_MIN * 6):
            try:
                A.lock_file(lock)
                break
            except OSError:
                time.sleep(10)
        else:
            return False, f"auto_refresh.py was still working after {WAIT_MIN} minutes"
        why, stem, doc = problem(gw, snap, datetime.now(timezone.utc))      # checked under the lock
        if why:
            return False, why
        if dry:
            return True, f"dry run: would publish {stem}"
        DST.mkdir(parents=True, exist_ok=True)
        for ext in (".parquet", ".json"):                                  # the .json last: the site picks its file by it
            tmp = DST / f"{stem}{ext}.tmp"
            shutil.copyfile(SRC / f"{stem}{ext}", tmp)
            os.replace(tmp, DST / f"{stem}{ext}")
        A.onside_export()
        state = json.loads(A.STATE.read_text()) if A.STATE.exists() else {}
        rc = A.deploy()
        A.record_deploy(state, rc, doc["deadline_utc"], datetime.now(timezone.utc))
        A.STATE.write_text(json.dumps(state, indent=1))
        return True, f"{stem} ({doc['model']['tag']}); deploy rc={rc}" + ("" if rc in (0, None) else ", retried every 30 min by auto_refresh.py")


if __name__ == "__main__":
    ok, text = publish(int(sys.argv[1]), sys.argv[2], "--dry-run" in sys.argv)
    print(text)
    sys.exit(0 if ok else 1)
