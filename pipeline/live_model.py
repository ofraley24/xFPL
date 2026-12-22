#!/usr/bin/env python3
"""Which model makes the published forecast, from the one line in pipeline/live_model.txt:

  v1                   analysis/26_forecast.py (13_xp_model.py + 30_availability.py)
  v2                   analysis/49_forecast_v2.py --live (48_xp_model_v2.py; docs/MODEL_V2.md)
  v2 from 2026-12-27   v2 for deadlines on or after that date (UTC), v1 for earlier ones

Read by weekly_refresh.py and cloud_state.py. The file is tracked, so the cloud shadow run follows it once pushed. A change
needs the owner's decision and a dated amendment. Switch-over: docs/MODEL_V2_SWITCH.md.
"""
import json
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILE = Path(__file__).resolve().parent / "live_model.txt"


def setting():
    """(model, start date 'YYYY-MM-DD' or None)"""
    s = FILE.read_text(encoding="utf-8").strip() if FILE.exists() else "v1"
    m = re.fullmatch(r"(v1|v2)|v2 from (\d{4}-\d{2}-\d{2})", s)
    if not m:
        raise SystemExit(f"live_model: {FILE} must hold v1, v2 or 'v2 from YYYY-MM-DD', not {s!r}")
    if m.group(2):
        datetime.strptime(m.group(2), "%Y-%m-%d")
    return m.group(1) or "v2", m.group(2)


def next_deadline():
    """FPL's next deadline (ISO, UTC) from the newest snapshot; None if there is none."""
    snaps = sorted(p for p in (ROOT / "data" / "raw" / "fpl_api").iterdir() if (p / "bootstrap.json").exists())
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    ev = json.loads((snaps[-1] / "bootstrap.json").read_text(encoding="utf-8"))["events"]
    return min((e["deadline_time"] for e in ev if e["deadline_time"] > now), default=None)


def live_model(deadline=None):
    """The model for a deadline (default: the next one)."""
    m, start = setting()
    if start is None:
        return m
    d = deadline or next_deadline()
    return "v2" if d is not None and d[:10] >= start else "v1"


if __name__ == "__main__":
    print(live_model(), "for the next deadline", next_deadline(), "| setting:", *setting())
