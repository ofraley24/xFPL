#!/usr/bin/env python3
"""Flags refresh: re-apply FPL's availability flags from a newer snapshot to this deadline's forecast.

The forecast (26_forecast.py) is made once per gameweek, when the previous gameweek's data are final, so FPL's
injury flags, chance of playing and news can be days old by the deadline. This script takes the newest FPL
snapshot before the next deadline and, when any player's status, chance of playing or news has changed since the
version on the site, recomputes ONLY the availability step for that forecast:
  model P(start), P(sub) (saved with the forecast, before flags) -> apply_flags with the new snapshot -> team
  balance (P(start) sums to 11 and P(sub) to the five-substitute mean per team-match, next gameweek) -> the full
  mixture (xP full and its distribution).
xP given a start, xP given a substitute appearance, their distributions, the probable XIs used in the
simulation and the event probabilities are the forecast's own and are not recomputed. Price, ownership, status
and news shown on the site are taken from the new snapshot.

The forecast file itself (forecast_<season>_gw<t>_<snapshot>.*) is never changed: it stays the archived forecast
that the track record scores (29_track_record.py). Output: data/forecasts/flags_<season>_gw<t>_<snapshot>.json
(+ .parquet), which the website's sync-data prefers when it is newer than the forecast for the same deadline.
Gates (all must pass, else nothing is written): deadline not passed; snapshot before the deadline; probabilities
valid; team balance; mixture consistent. A player no longer in FPL's list is treated as not available.
Exit codes: 0 written, 3 nothing to do (no forecast for this deadline, a v4 forecast, no newer snapshot or no flag change),
1 a gate failed. Options: --dry-run (report, write nothing), --snapshot <dir name> (default newest),
--force (write even if no flag changed); for tests only: --forecasts <dir> (default data/forecasts),
--now <ISO time, UTC> (default now).
"""
import importlib.util
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
FORECASTS = DATA / "forecasts"
SNAPS = DATA / "raw" / "fpl_api"


def load_mod(name, path):
    sp = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


F26 = load_mod("f26", "analysis/26_forecast.py")
X13 = F26.X13


def snap_time(name):
    return pd.Timestamp(datetime.strptime(name, "%Y%m%dT%H%M%SZ"))


def flag_state(boot, ids):
    return {e["id"]: (e["status"], e["chance_of_playing_next_round"], e["news"] or "")
            for e in boot["elements"] if e["id"] in ids}


def pmf_json(v):
    """As 26_forecast.write: probabilities from the lowest to the highest score with p >= 0.0005, total kept at 1."""
    v = np.asarray(v, float)
    nz = np.flatnonzero(v >= 0.0005)
    lo, hi = nz.min(), nz.max()
    p = np.round(v[lo:hi + 1], 4)
    p[np.argmax(p)] += round(1 - p.sum(), 4)
    return {"lo": int(lo + X13.PMF_LO), "p": [float(x) for x in p]}


def main():
    global FORECASTS
    args = sys.argv[1:]
    dry, force = "--dry-run" in args, "--force" in args
    if "--forecasts" in args:
        FORECASTS = Path(args[args.index("--forecasts") + 1])
    snap, boot, _fixtures = F26.latest_snapshot(args[args.index("--snapshot") + 1] if "--snapshot" in args else None)
    ev = pd.DataFrame(boot["events"])
    ev["deadline"] = pd.to_datetime(ev.deadline_time, utc=True).dt.tz_localize(None)
    now = (pd.Timestamp(args[args.index("--now") + 1]) if "--now" in args
           else pd.Timestamp(datetime.now(timezone.utc)).tz_localize(None))
    upcoming = ev[ev.deadline > now].sort_values("deadline")
    if upcoming.empty:
        print("flags refresh: no upcoming deadline")
        sys.exit(3)
    t, deadline = int(upcoming.iloc[0].id), upcoming.iloc[0].deadline
    season = pd.read_csv(DATA / "fpl" / "fpl_events.csv").season.iloc[0]
    name = re.compile(rf"forecast_{re.escape(season)}_gw{t:02d}_(\d{{8}}T\d{{6}}Z)\.parquet")
    base = sorted(f for f in FORECASTS.glob(f"forecast_{season}_gw{t:02d}_*.parquet") if name.match(f.name))
    if not base:
        print(f"flags refresh: no forecast for GW{t} yet")
        sys.exit(3)
    base_pq = base[-1]
    base_snap = name.match(base_pq.name).group(1)
    tag = json.loads(base_pq.with_suffix(".json").read_text(encoding="utf-8"))["model"]["tag"]
    if tag.startswith("v4"):   # flags are inputs of v4's availability model: the multiplier here would count them twice
        print(f"flags refresh: {base_pq.name} is a v4 forecast ({tag}); its late run picks up new flags; nothing to do")
        sys.exit(3)
    out = pd.read_parquet(base_pq)
    if not {"p_start_model", "pmf", "pmf_sub"} <= set(out.columns):
        print(f"flags refresh: {base_pq.name} predates the flags refresh (no saved model probabilities); nothing to do")
        sys.exit(3)
    prev = sorted(FORECASTS.glob(f"flags_{season}_gw{t:02d}_*.json"))
    prev = [p for p in prev if p.stem.split("_")[-1] > base_snap]
    prev_snap = prev[-1].stem.split("_")[-1] if prev else base_snap
    if snap.name <= prev_snap and not force:
        print(f"flags refresh: GW{t}: newest snapshot {snap.name} is not newer than the site's flags ({prev_snap})")
        sys.exit(3)
    ids = set(out.element.unique())
    old = flag_state(json.load(open(SNAPS / prev_snap / "bootstrap.json")), ids)
    new = flag_state(boot, ids)
    changed = sorted(i for i in ids if old.get(i) != new.get(i))
    names = {e["id"]: e["web_name"] for e in boot["elements"]}
    print(f"flags refresh: GW{t}, forecast {base_snap}, site flags {prev_snap}, snapshot {snap.name}: "
          f"{len(changed)} player(s) changed" + (": " + ", ".join(names.get(i, str(i)) for i in changed[:15]) if changed else ""))
    if not changed and not force:
        sys.exit(3)

    gates = []

    def gate(nm, ok, detail=""):
        gates.append((nm, bool(ok), detail))
        print(("PASS " if ok else "FAIL ") + nm + ("  " + detail if detail else ""), flush=True)

    snap_t = snap_time(snap.name)
    gate("F1 deadline not passed", now < deadline, f"now {now:%Y-%m-%d %H:%M} UTC, deadline {deadline}")
    gate("F1 snapshot taken before the deadline", snap_t < deadline, f"snapshot {snap_t}")
    el = pd.DataFrame(boot["elements"]).set_index("id")
    missing = sorted(ids - set(el.index))
    if missing:   # removed from FPL's list since the forecast (e.g. left the league): treated as not available
        print(f"not in the snapshot, treated as unavailable: {missing}")
        el = pd.concat([el, pd.DataFrame({"status": "n", "chance_of_playing_next_round": 0.0, "news": ""}, index=missing)])

    doc = json.loads(base_pq.with_suffix(".json").read_text(encoding="utf-8"))
    n_sub = float(doc["availability"]["sub_target"])
    out["pmf"] = [np.asarray(v, float) for v in out.pmf]
    out["pmf_sub"] = [np.asarray(v, float) for v in out.pmf_sub]
    out["p_none"], out["p_start"], out["p_sub"] = out.p_none_model, out.p_start_model, out.p_sub_model
    out = F26.apply_flags(out, el, snap_t, t)
    out = F26.balance(out, t, n_sub)
    P = out[["p_none", "p_start", "p_sub"]].to_numpy()
    gate("F3 probabilities valid", bool(np.allclose(P.sum(1), 1) and (P >= -1e-12).all()))
    s_start, s_sub = F26.team_sums(out, t)
    gate("F3 next gameweek: P(start) sums to 11 and P(sub) to the five-substitute mean per team-match",
         bool(np.allclose(s_start, 11, atol=1e-6) and np.allclose(s_sub, n_sub, atol=1e-6)),
         f"P(start) {s_start.min():.3f}-{s_start.max():.3f}; P(sub) {s_sub.min():.3f}-{s_sub.max():.3f}")
    out, mix_ok = F26.mixture(out)
    gate("F4 mixture distribution consistent with the full expectation", mix_ok)
    if not all(g[1] for g in gates):
        print("GATES FAILED: nothing written")
        sys.exit(1)

    # ---- the site's document: the forecast's own, with availability, the full model and FPL's fields updated
    r3 = lambda x: None if pd.isna(x) else round(float(x), 3)
    rows = out.set_index(["element", "fixture"])
    d_xp = []
    for p in doc["players"]:
        e = el.loc[p["id"]]
        if p["id"] in missing:
            p.update({"status": "n", "chance_next": 0})
        else:
            p.update({"price": e.now_cost / 10, "own": float(e.selected_by_percent), "status": e.status,
                      "chance_next": None if pd.isna(e.chance_of_playing_next_round) else int(e.chance_of_playing_next_round),
                      "news": e.news or ""})
        for f in p["fixtures"]:
            r = rows.loc[(p["id"], f["fixture"])]
            d_xp.append(abs(float(r.xp_full) - (f["full"]["xp"] or 0)))
            f.update({"p_start": r3(r.p_start), "p_sub": r3(r.p_sub)})
            f["full"] = {"xp": r3(r.xp_full), "q10": int(r.q10_full), "q50": int(r.q50_full), "q90": int(r.q90_full),
                         "p5": r3(r.p_ge5_full), "p10": r3(r.p_ge10_full), "pmf": pmf_json(r.pmf_full)}
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    doc["generated_utc"] = stamp
    doc["availability"] = {**doc["availability"], "flags_snapshot_utc": snap.name,
                           "flags_refresh": {"base_snapshot_utc": base_snap, "changed_players": len(changed),
                                             "generated_utc": stamp}}
    doc["gates"] = doc["gates"] + [{"name": n, "pass": ok, "detail": dt} for n, ok, dt in gates]
    print(f"{len(gates)}/{len(gates)} gates passed; full xP changed by up to {max(d_xp):.2f} (mean {np.mean(d_xp):.3f}) per player-fixture")
    if dry:
        print("dry run: nothing written")
        return
    stem = f"flags_{season}_gw{t:02d}_{snap.name}"
    pq = out.drop(columns=["pmf_full"]).copy()
    pq["pmf"], pq["pmf_sub"] = [list(map(float, v)) for v in out.pmf], [list(map(float, v)) for v in out.pmf_sub]
    pq.to_parquet(FORECASTS / f"{stem}.parquet", index=False)
    (FORECASTS / f"{stem}.json").write_text(json.dumps(doc, separators=(",", ":")))
    print(f"wrote {FORECASTS / stem}.json and .parquet")


if __name__ == "__main__":
    main()
