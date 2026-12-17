#!/usr/bin/env python3
"""Historical FPL flags and transfers about 24 h and 48 h before each deadline (docs/AVAILABILITY_FLAGS_PLAN.md, 0).

FPL's API keeps no history of injury flags, news or the transfers made so far in a window, so they are taken from
two archives of its player list (`bootstrap-static`):
  * Wayback Machine captures (web.archive.org, 2019 onward, irregular times). The capture nearest each target time
    (deadline - 24 h, deadline - 48 h; within 12 h, at least 1 h before the deadline) is downloaded once into
    data/raw/wayback_bootstrap/<timestamp>.json.gz, raw bytes as served; _targets.json maps captures to targets.
  * The FPL-Core-Insights git history (data/raw/fpl_core_insights/repo, cloned by pipeline/core_insights.py):
    its season playerstats file is committed 2-3 times a day from 2024-12-30; the commit time is the snapshot time.
Deadlines are the master table's (first kickoff - 90 min). A Wayback capture is kept only if FPL's next gameweek in
it equals the target's round; its exact deadline is taken from the capture.
Output: data/interim/hist_flags_transfers.parquet, one row per (season, round, target_h, element, source), with
`snapshot_utc`, `deadline`, `hours_before` and `best` (the snapshot closest to the target time, per target).
Options: --no-download (use the captures already on disk). Polite: one request at a time, 1.5 s apart.
"""
import gzip
import io
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import requests

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
WB = DATA / "raw" / "wayback_bootstrap"
CI_REPO = DATA / "raw" / "fpl_core_insights" / "repo"
OUT = DATA / "interim" / "hist_flags_transfers.parquet"
API = "https://fantasy.premierleague.com/api/bootstrap-static/"
TARGETS_H = (24, 48)
CI_FILES = {"2024-25": "data/2024-2025/playerstats/playerstats.csv", "2025-26": "data/2025-2026/playerstats.csv",
            "2026-27": "data/2026-2027/playerstats.csv"}
COLS = ["element", "status", "chance_of_playing_next_round", "chance_of_playing_this_round", "news", "news_added",
        "transfers_in_event", "transfers_out_event", "selected_by_percent", "now_cost"]


def deadlines():
    m = pd.read_parquet(DATA / "analysis" / "master.parquet", columns=["season", "round", "deadline"])
    return m.groupby(["season", "round"]).deadline.first().reset_index()


def nearest(times, dl, T):
    """Index of the time nearest dl - T hours, within 12 h and at least 1 h before dl; None if none."""
    target = dl - pd.Timedelta(hours=T)
    w = times[(times <= dl - pd.Timedelta(hours=1)) & ((times - target).abs() <= pd.Timedelta(hours=12))]
    return None if w.empty else (w - target).abs().idxmin()


def wayback(download=True):
    WB.mkdir(parents=True, exist_ok=True)
    S = requests.Session()
    S.headers["User-Agent"] = "research-script (personal FPL model; low rate)"
    cdx_file = WB / "_cdx.json"
    if download:
        r = S.get("https://web.archive.org/cdx/search/cdx", timeout=120,
                  params={"url": API, "output": "json", "fl": "timestamp,statuscode,length", "filter": "statuscode:200"})
        r.raise_for_status()
        cdx_file.write_text(r.text)
    d = pd.DataFrame(json.loads(cdx_file.read_text())[1:], columns=["ts", "code", "len"]).drop_duplicates("ts")
    d["t"] = pd.to_datetime(d.ts, format="%Y%m%d%H%M%S")
    want = {}
    for _, r in deadlines().query("season >= '2019-20'").iterrows():
        for T in TARGETS_H:
            k = nearest(d.t, r.deadline, T)
            if k is not None:
                want.setdefault(d.ts[k], []).append(f"{r.season} GW{r['round']} T-{T}")
    (WB / "_targets.json").write_text(json.dumps(want, indent=0))
    if download:
        todo = [ts for ts in sorted(want) if not (WB / f"{ts}.json.gz").exists()]
        print(f"wayback: {len(want)} captures, {len(todo)} to download", flush=True)
        for ts in todo:
            for attempt in range(4):
                try:
                    r = S.get(f"https://web.archive.org/web/{ts}id_/{API}", timeout=60,
                              headers={"Accept-Encoding": "identity"}, stream=True)
                    body = r.raw.read(decode_content=False)
                    if r.status_code == 200 and len(body) > 10000:
                        (WB / f"{ts}.json.gz").write_bytes(body)
                        break
                except requests.RequestException as ex:
                    print(ts, "error", ex, flush=True)
                time.sleep(10 * (attempt + 1))
            else:
                print(ts, "FAILED", flush=True)
            time.sleep(1.5)
    parts, dropped = [], []
    for ts, labels in want.items():
        f = WB / f"{ts}.json.gz"
        if not f.exists():
            continue
        raw = f.read_bytes()
        b = json.loads(gzip.decompress(raw) if raw[:2] == b"\x1f\x8b" else raw)
        nxt = next((ev for ev in b["events"] if ev.get("is_next")), None)
        el = pd.DataFrame(b["elements"]).rename(columns={"id": "element"})
        el = el[[c for c in COLS if c in el]]
        for lab in labels:
            season, gw, T = lab.split()
            rnd, T = int(gw[2:]), int(T[2:])
            if nxt is None or nxt["id"] != rnd:
                dropped.append((lab, ts))
                continue
            parts.append(el.assign(season=season, round=rnd, target_h=T, snapshot_utc=pd.Timestamp(ts),
                                   deadline=pd.Timestamp(nxt["deadline_time"]).tz_convert(None),
                                   total_players=b.get("total_players"), source="wayback"))
    print(f"wayback: dropped {len(dropped)} (next gameweek differs): {dropped}")
    return pd.concat(parts, ignore_index=True)


def core_insights():
    def git(*a):
        return subprocess.run(["git", "-C", str(CI_REPO), *a], check=True, capture_output=True, text=True,
                              encoding="utf-8").stdout
    e, parts = deadlines(), []
    for season, path in CI_FILES.items():
        c = pd.DataFrame([l.split() for l in git("log", "--format=%H %ct", "origin/main", "--", path).splitlines()],
                         columns=["sha", "ct"])
        c["t"] = pd.to_datetime(c.ct.astype(int), unit="s")
        for _, r in e[e.season == season].iterrows():
            for T in TARGETS_H:
                k = nearest(c.t, r.deadline, T)
                if k is None:
                    continue
                df = pd.read_csv(io.StringIO(git("show", f"{c.sha[k]}:{path}")), low_memory=False)
                df = df[df.gw == df.gw.max()].rename(columns={"id": "element"})
                parts.append(df[[x for x in COLS if x in df]].assign(
                    season=season, round=r["round"], target_h=T, snapshot_utc=c.t[k], deadline=r.deadline,
                    source="core_insights"))
    return pd.concat(parts, ignore_index=True)


def main():
    W = wayback(download="--no-download" not in sys.argv)
    C = core_insights()
    A = pd.concat([W, C], ignore_index=True)
    A["hours_before"] = (A.deadline - A.snapshot_utc).dt.total_seconds() / 3600
    A["selected_by_percent"] = pd.to_numeric(A.selected_by_percent, errors="coerce")
    key = ["season", "round", "target_h"]
    snap = A.drop_duplicates(key + ["source"])[key + ["source", "hours_before"]]
    snap["off"] = (snap.hours_before - snap.target_h).abs()
    best = snap.sort_values(["off", "source"]).drop_duplicates(key)[key + ["source"]].assign(best=True)
    A = A.merge(best, on=key + ["source"], how="left")
    A["best"] = A.best.fillna(False).astype(bool)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    A.to_parquet(OUT, index=False)
    B = A[A.best].drop_duplicates(key)
    print(B.pivot_table(index="season", columns="target_h", values="round", aggfunc="nunique"))
    both = A.merge(A, on=key + ["element"], suffixes=("_w", "_c"))
    both = both[(both.source_w == "wayback") & (both.source_c == "core_insights")
                & ((both.snapshot_utc_w - both.snapshot_utc_c).abs() <= pd.Timedelta(hours=3))]
    if len(both):
        eq = lambda c: ((both[c + "_w"] == both[c + "_c"]) | (both[c + "_w"].isna() & both[c + "_c"].isna())).mean()
        print(f"sources within 3 h ({len(both)} rows): status equal {eq('status'):.4f}, chance equal "
              f"{eq('chance_of_playing_next_round'):.4f}, transfers in corr "
              f"{np.corrcoef(both.transfers_in_event_w, both.transfers_in_event_c)[0, 1]:.4f}")
    print(f"wrote {OUT} ({len(A):,} rows)")


if __name__ == "__main__":
    main()
