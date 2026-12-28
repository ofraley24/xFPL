#!/usr/bin/env python3
"""Which model makes the published forecast, from the one line in pipeline/live_model.txt:

  v1                   analysis/26_forecast.py (13_xp_model.py + 30_availability.py)
  v2                   analysis/49_forecast_v2.py --live (48_xp_model_v2.py; docs/MODEL_V2.md)
  v4                   v2 straight after the previous gameweek, then replaced by v4 about a day before the deadline and again
                       5 to 2 hours before it (57_forecast_v4.py, run by v3_review.py, published by publish_v4.py; docs/MODEL_V4.md)
  v4 from 2026-12-27   or several, as in: v2 from 2026-12-27, v4 from 2027-01-02
                       each for deadlines on or after its date (UTC), v1 for earlier ones

The site calls v4 "version 2" (owner's decision, 2026-12-28); code, files and tags keep v4.

Read by weekly_refresh.py, v3_review.py, publish_v4.py and cloud_state.py. The file is tracked, so the cloud shadow run follows it
once pushed. A change needs the owner's decision and a dated amendment. Switch-over: docs/MODEL_V2_SWITCH.md, docs/MODEL_V4.md.
"""
import json
import re
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FILE = Path(__file__).resolve().parent / "live_model.txt"
FORECASTS = ROOT / "data" / "forecasts"


def setting():
    """[(model, start date 'YYYY-MM-DD' or None)], in date order."""
    s = FILE.read_text(encoding="utf-8").strip() if FILE.exists() else "v1"
    if s in ("v1", "v2", "v4"):
        return [(s, None)]
    out = []
    for part in s.split(","):
        m = re.fullmatch(r"(v2|v4) from (\d{4}-\d{2}-\d{2})", part.strip())
        if not m:
            raise SystemExit(f"live_model: {FILE} must hold v1, v2, v4 or 'v2 from YYYY-MM-DD, v4 from YYYY-MM-DD', not {s!r}")
        datetime.strptime(m.group(2), "%Y-%m-%d")
        out.append((m.group(1), m.group(2)))
    if [d for _, d in out] != sorted({d for _, d in out}):
        raise SystemExit(f"live_model: the dates in {FILE} must be in order and different: {s!r}")
    return out


def next_deadline():
    """FPL's next deadline (ISO, UTC) from the newest snapshot; None if there is none."""
    snaps = sorted(p for p in (ROOT / "data" / "raw" / "fpl_api").iterdir() if (p / "bootstrap.json").exists())
    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    ev = json.loads((snaps[-1] / "bootstrap.json").read_text(encoding="utf-8"))["events"]
    return min((e["deadline_time"] for e in ev if e["deadline_time"] > now), default=None)


def live_model(deadline=None):
    """The model for a deadline (default: the next one)."""
    rules = setting()
    if rules[0][1] is None:
        return rules[0][0]
    d = deadline or next_deadline()
    return next((m for m, start in reversed(rules) if d is not None and d[:10] >= start), "v1")


def v4_on_site(deadline=None):
    """Name of the forecast file on the site for a deadline (default: the next one) if v4 made it, else None."""
    d = deadline or next_deadline()
    f = sorted(FORECASTS.glob("forecast_*_gw*_*.json"))
    if not f or d is None:
        return None
    doc = json.loads(f[-1].read_text(encoding="utf-8"))
    return f[-1].name if doc["deadline_utc"][:16] == d[:16] and doc["model"]["tag"].startswith("v4") else None


if __name__ == "__main__":
    print(live_model(), "for the next deadline", next_deadline(), "| setting:", setting())
