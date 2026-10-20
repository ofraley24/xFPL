#!/usr/bin/env python3
"""Ownership, starts, captaincy and effective ownership (EO) among the top 10k and top 100k FPL managers.

    python pipeline/12_fetch_elite_ownership.py              # the gameweek whose deadline passed last
    python pipeline/12_fetch_elite_ownership.py --gw 7       # a given gameweek (picks stay public all season)
    python pipeline/12_fetch_elite_ownership.py --max-minutes 30   # stop early; rerun to resume from the cache

Public endpoints only (no login), one worker, at most ~5 requests a second, backoff on 429/5xx:
  /api/leagues-classic/314/standings/?page_standings=N   overall league, 50 managers a page
  /api/entry/{id}/event/{gw}/picks/                      a manager's 15 picks, captain, vice, chip
Design (docs/ELITE_OWNERSHIP.md):
  * top 10k: a census. Standings pages 1-200 and every manager's picks.
  * top 100k: the census above plus a sample of ranks 10,001-100,000 (pages 201-2000): --sample-pages pages
    drawn at random, then --per-page managers drawn at random within each page. Every manager in the stratum
    has the same chance of selection; the stratum estimate is combined with the census by rank share (10%/90%)
    and its 95% margin uses the two-stage (page, manager) variance.
  * validation: the same two-stage sampler run on the top 10k (2,000 managers), against the census; one draw is
    reported, plus 1,000 replicate draws for the coverage of the 95% margins.
Picks are hidden until the deadline, and once the gameweek is played the API returns them after automatic
substitutions; those are undone here, so XI, bench and captain are as entered at the deadline. EO counts XI 1,
captain 2 (triple captain 3), bench 0 (1 under bench boost); the vice-captain counts as a plain starter.
Cache (resumable): data/raw/fpl_elite/<season>/gw<NN>/. Output: data/ownership/elite_<season>_gw<NN>.parquet,
data/ownership/elite_<season>_gw<NN>.json, and data/forecasts/elite_ownership.json (newest gameweek, for the site).
"""
import argparse
import json
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA, DOCS, SEED  # noqa: E402

BASE = "https://fantasy.premierleague.com/api"
HEADERS = {"User-Agent": "Mozilla/5.0 (research; xFPL project)"}
OVERALL = 314
PAGE = 50
TOP_PAGES = 200                    # top 10k
POOL_PAGES = 2000                  # top 100k
MIN_INTERVAL = 0.2                 # seconds between requests: ~5 a second
Z = 1.959964


class Fetcher:
    def __init__(self, deadline_ts):
        self.last = 0.0
        self.n = 0
        self.retries = 0
        self.deadline_ts = deadline_ts

    def get(self, path, tries=7):
        for i in range(tries):
            if self.deadline_ts and time.time() > self.deadline_ts:
                raise TimeoutError("time budget used up")
            wait = MIN_INTERVAL - (time.time() - self.last)
            if wait > 0:
                time.sleep(wait)
            self.last = time.time()
            self.n += 1
            try:
                r = requests.get(f"{BASE}/{path}", headers=HEADERS, timeout=30)
            except requests.RequestException:
                r = None
            if r is not None and r.status_code == 200:
                return r.json()
            if r is not None and r.status_code == 404:
                return None
            if r is not None and r.status_code not in (429,) and r.status_code < 500:
                r.raise_for_status()
            self.retries += 1
            ra = r.headers.get("Retry-After") if r is not None else None
            time.sleep(float(ra) if ra and ra.isdigit() else min(5 * 2 ** i, 300))
        raise RuntimeError(f"{path}: gave up after {tries} tries")


def jsonl_load(path, key):
    out = {}
    if path.exists():
        for ln in path.read_text().splitlines():
            if ln.strip():
                try:
                    rec = json.loads(ln)
                except json.JSONDecodeError:   # a line cut off by an interrupted run
                    continue
                out[rec[key]] = rec
    return out


def jsonl_append(path, rec):
    with open(path, "a") as fh:
        fh.write(json.dumps(rec, separators=(",", ":")) + "\n")


def season_label(boot):
    m = re.search(r"/(\d{4})_(\d{2})/", boot["game_config"]["settings"]["static_content_url"])
    return f"{m.group(1)}-{m.group(2)}"


def deadline_team(rec):
    """15 rows (element, xi, bench, captain, vice) as entered at the deadline: automatic substitutions undone."""
    pos = {p["element"]: p["position"] for p in rec["picks"]}
    for s in rec.get("automatic_subs") or []:
        a, b = s["element_in"], s["element_out"]
        if a in pos and b in pos:
            pos[a], pos[b] = pos[b], pos[a]
    return [(p["element"], pos[p["element"]] <= 11, p["is_captain"], p["is_vice_captain"]) for p in rec["picks"]]


def manager_rows(entry, rec):
    chip = rec.get("active_chip")
    rows = []
    for el, xi, cap, vice in deadline_team(rec):
        eo = (3 if chip == "3xc" else 2) if cap else (1 if xi or chip == "bboost" else 0)
        rows.append((entry, el, 1, int(xi), int(cap), int(vice), eo))
    return rows


METRICS = ("own", "start", "captain", "eo")


def matrices(entries, picks, elements):
    """{metric: array managers x elements} for managers with picks, and the list of those managers."""
    col = {el: j for j, el in enumerate(elements)}
    ok = [e for e in dict.fromkeys(entries) if picks.get(e, {}).get("data")]
    mats = {k: np.zeros((len(ok), len(elements))) for k in METRICS}
    for i, e in enumerate(ok):
        for _, el, own, start, cap, _vice, eo in manager_rows(e, picks[e]["data"]):
            j = col[el]
            mats["own"][i, j] += own
            mats["start"][i, j] += start
            mats["captain"][i, j] += cap
            mats["eo"][i, j] += eo
    return mats, {e: i for i, e in enumerate(ok)}


def two_stage(sample, mats, row, n_pages_pool):
    """Mean per manager and its standard error under a two-stage sample: pages without replacement from
    n_pages_pool, then m managers without replacement from the page's 50 (Cochran 1977, ch. 10, equal sizes).
    sample: {page: [entry, ...]}. Managers without picks (deleted teams) are dropped, so m can vary slightly;
    the formula uses the mean m. Returns ({metric: est}, {metric: se}, managers, pages)."""
    groups = [[row[e] for e in es if e in row] for es in sample.values()]
    groups = [g for g in groups if g]
    n = len(groups)
    mbar = np.mean([len(g) for g in groups])
    f1, f2 = n / n_pages_pool, mbar / PAGE
    est, se = {}, {}
    for k, M in mats.items():
        means = np.array([M[g].mean(axis=0) for g in groups])
        within = np.array([M[g].var(axis=0, ddof=1) if len(g) > 1 else np.zeros(M.shape[1]) for g in groups])
        var = (1 - f1) * means.var(axis=0, ddof=1) / n + f1 * (1 - f2) * within.mean(axis=0) / (n * mbar)
        est[k], se[k] = means.mean(axis=0), np.sqrt(np.clip(var, 0, None))
    return est, se, sum(map(len, groups)), n


def draw_sample(rng, pages, n_pages, per_page, roster):
    """roster: {page: [entry]*50}. Returns {page: [entries]}."""
    chosen = rng.choice(pages, size=n_pages, replace=False)
    return {int(p): [roster[p][i] for i in sorted(rng.choice(len(roster[p]), size=min(per_page, len(roster[p])),
                                                             replace=False))] for p in sorted(chosen)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gw", type=int)
    ap.add_argument("--sample-pages", type=int, default=1000, help="pages drawn from ranks 10,001-100,000")
    ap.add_argument("--per-page", type=int, default=5, help="managers drawn within each sampled page")
    ap.add_argument("--val-pages", type=int, default=100, help="validation: pages drawn from the top 10k")
    ap.add_argument("--val-per-page", type=int, default=20)
    ap.add_argument("--replicates", type=int, default=1000)
    ap.add_argument("--max-minutes", type=float, help="stop fetching after this long (exit 3); rerun resumes")
    a = ap.parse_args()
    t0 = time.time()
    f = Fetcher(t0 + 60 * a.max_minutes if a.max_minutes else None)

    boot = f.get("bootstrap-static/")
    season = season_label(boot)
    now = datetime.now(timezone.utc)
    locked = [e for e in boot["events"] if datetime.fromisoformat(e["deadline_time"].replace("Z", "+00:00")) <= now]
    gw = a.gw or (locked[-1]["id"] if locked else None)
    if gw is None or gw not in {e["id"] for e in locked}:
        print(f"no locked gameweek to fetch (gw={gw}); picks are hidden until the deadline")
        return 0
    cache = DATA / "raw" / "fpl_elite" / season / f"gw{gw:02d}"
    cache.mkdir(parents=True, exist_ok=True)
    st_path, pk_path = cache / "standings.jsonl", cache / "picks.jsonl"
    standings, picks = jsonl_load(st_path, "page"), jsonl_load(pk_path, "entry")
    rec = {"source": "elite_ownership", "run_utc": now.strftime("%Y%m%dT%H%M%SZ"), "season": season, "gw": gw}
    print(f"elite ownership {season} GW{gw}: cache has {len(standings)} standings pages, {len(picks)} picks")

    # sample design, fixed per gameweek so that a resumed run asks for the same managers
    rng = np.random.default_rng([SEED, gw])
    pool_pages = rng.choice(np.arange(TOP_PAGES + 1, POOL_PAGES + 1), size=a.sample_pages, replace=False)
    pool_pos = {int(p): sorted(rng.choice(PAGE, size=a.per_page, replace=False).tolist()) for p in pool_pages}
    need_pages = list(range(1, TOP_PAGES + 1)) + sorted(pool_pos)

    status = 0
    try:
        for i, p in enumerate(need_pages, 1):
            if p in standings:
                continue
            d = f.get(f"leagues-classic/{OVERALL}/standings/?page_standings={p}")
            r = {"page": p, "fetched_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                 "last_updated_data": d.get("last_updated_data"),
                 "results": [{k: x[k] for k in ("entry", "rank", "last_rank", "total", "event_total")}
                             for x in d["standings"]["results"]]}
            jsonl_append(st_path, r)
            standings[p] = r
            if i % 100 == 0:
                print(f"  standings {i}/{len(need_pages)}", flush=True)

        top = []
        seen = set()
        for p in range(1, TOP_PAGES + 1):
            for x in standings[p]["results"]:
                if x["entry"] not in seen:          # ranks can shift while the pages are read
                    seen.add(x["entry"])
                    top.append(x["entry"])
        pool = {p: [standings[p]["results"][i]["entry"] for i in pos if i < len(standings[p]["results"])]
                for p, pos in pool_pos.items()}
        want = top + [e for es in pool.values() for e in es if e not in seen]
        todo = [e for e in want if e not in picks]
        print(f"  picks: {len(want)} managers, {len(todo)} to fetch (~{len(todo) * MIN_INTERVAL / 60:.0f} min)",
              flush=True)
        for i, e in enumerate(todo, 1):
            d = f.get(f"entry/{e}/event/{gw}/picks/")
            r = {"entry": e, "data": None if d is None else
                 {"active_chip": d.get("active_chip"), "automatic_subs": d.get("automatic_subs") or [],
                  "picks": [{k: x[k] for k in ("element", "position", "is_captain", "is_vice_captain")}
                            for x in d["picks"]],
                  "overall_rank": (d.get("entry_history") or {}).get("overall_rank")}}
            jsonl_append(pk_path, r)
            picks[e] = r
            if i % 500 == 0:
                print(f"  picks {i}/{len(todo)} ({f.retries} retries so far)", flush=True)
    except TimeoutError:
        status = 3
        print(f"time budget used up; rerun to resume ({len(picks)} picks cached)")
    rec.update({"requests": f.n, "retries": f.retries, "standings_pages": len(standings), "picks_cached": len(picks)})
    if status:
        rec["complete"] = False
        _log(rec)
        return status

    od = DATA / "ownership"
    base = od / f"elite_{season}_gw{gw:02d}"
    if f.n == 1 and Path(f"{base}.parquet").exists():   # nothing new since the last complete run
        print(f"up to date: {base}.parquet")
        return 0

    # ---- estimates
    elements = sorted({x["element"] for r in picks.values() if r["data"] for x in r["data"]["picks"]})
    mats, row = matrices(want, picks, elements)
    top_rows = [row[e] for e in top if e in row]
    n_top = len(top_rows)
    top10 = {k: M[top_rows].mean(axis=0) for k, M in mats.items()}
    st, st_se, n_st, np_st = two_stage(pool, mats, row, POOL_PAGES - TOP_PAGES)
    share = TOP_PAGES / POOL_PAGES                       # the census is 10% of the top 100k
    els = elements
    meta = pd.DataFrame(boot["elements"]).set_index("id")
    teams = {t["id"]: t["short_name"] for t in boot["teams"]}
    out = pd.DataFrame(index=pd.Index(els, name="element"))
    out["web_name"] = meta["web_name"].reindex(els)
    out["team"] = meta["team"].reindex(els).map(teams)
    out["position"] = meta["element_type"].reindex(els).map({1: "GKP", 2: "DEF", 3: "MID", 4: "FWD"})
    out["overall_own"] = meta["selected_by_percent"].reindex(els).astype(float) / 100
    for k in ("own", "start", "captain", "eo"):
        out[f"top10k_{k}"] = top10[k]
        out[f"top100k_{k}"] = share * top10[k] + (1 - share) * st[k]
        out[f"top100k_{k}_moe"] = Z * (1 - share) * st_se[k]
    out = out.sort_values("top10k_eo", ascending=False)

    # ---- validation on the top 10k: one draw, then replicate draws for coverage
    roster = {p: [x["entry"] for x in standings[p]["results"]] for p in range(1, TOP_PAGES + 1)}
    vrng = np.random.default_rng([SEED, gw, 1])
    val = []
    for r_i in range(a.replicates):
        smp = draw_sample(vrng, list(range(1, TOP_PAGES + 1)), a.val_pages, a.val_per_page, roster)
        est, se, n_v, _ = two_stage(smp, mats, row, TOP_PAGES)
        rowv = {}
        for k in ("own", "captain", "eo"):
            err = est[k] - top10[k]
            moe = Z * se[k]
            big = top10[k] >= 0.05            # players that matter: >= 5% in the census
            rowv[k] = {"mae": float(np.abs(err[big]).mean()), "max_abs": float(np.abs(err[big]).max()),
                       "rmse": float(np.sqrt((err[big] ** 2).mean())), "mean_moe": float(moe[big].mean()),
                       "covered": float((np.abs(err[big]) <= moe[big]).mean()), "n_players": int(big.sum())}
        rowv["n"] = n_v
        val.append(rowv)
        if r_i == 0:
            first = pd.DataFrame({"eo": est["eo"], "eo_se": se["eo"]}, index=els)
    v0 = val[0]
    validation = {
        "design": f"{a.val_pages} of {TOP_PAGES} pages x {a.val_per_page} managers = {v0['n']} managers",
        "one_draw": {k: v0[k] for k in ("own", "captain", "eo")},
        "replicates": a.replicates,
        "coverage_95": {k: float(np.mean([r[k]["covered"] for r in val])) for k in ("own", "captain", "eo")},
        "mean_mae": {k: float(np.mean([r[k]["mae"] for r in val])) for k in ("own", "captain", "eo")},
        "mean_moe": {k: float(np.mean([r[k]["mean_moe"] for r in val])) for k in ("own", "captain", "eo")},
        "note": "players with >= 5% in the census; errors and margins in fractions (0.01 = 1 point)",
    }
    first = first.reindex(out.index)
    val_top = pd.DataFrame({"web_name": out["web_name"], "census_eo": out["top10k_eo"], "sample_eo": first["eo"],
                            "moe": Z * first["eo_se"]}).head(15)

    chips_top = pd.Series([picks[e]["data"]["active_chip"] for e in top if picks[e]["data"]]).value_counts()
    upd = sorted({standings[p]["last_updated_data"] for p in standings})
    summary = {
        "season": season, "gw": gw, "run_utc": rec["run_utc"],
        "standings_last_updated": upd[-1] if upd else None, "standings_updates_seen": len(upd),
        "top10k_managers": n_top, "top10k_missing_picks": len(top) - n_top,
        "top100k_sample_managers": n_st, "top100k_sample_pages": np_st, "per_page": a.per_page,
        "top10k_chips": {str(k): int(v) for k, v in chips_top.items()},
        "max_moe_top100k": {k: float(out[f"top100k_{k}_moe"].max()) for k in ("own", "captain", "eo")},
        "validation": validation,
    }
    od.mkdir(parents=True, exist_ok=True)
    out.reset_index().to_parquet(f"{base}.parquet", index=False)
    export = {
        "schema": 1, **{k: summary[k] for k in ("season", "gw", "run_utc", "standings_last_updated",
                                                 "top10k_managers", "top100k_sample_managers", "top10k_chips")},
        "note": f"Picks entered at the GW{gw} deadline (automatic substitutions undone). Before the next deadline "
                "these are last gameweek's teams. top100k = top-10k census + random sample of ranks 10,001-100,000; "
                "*_moe is the 95% sampling margin (fraction). EO: XI 1, captain 2, triple captain 3, bench 0 "
                "(1 under bench boost).",
        "players": [{"id": int(i), **{k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
                                      for k, v in r.items()}}
                    for i, r in out[(out["top10k_own"] > 0) | (out["top100k_own"] > 0)].iterrows()],
    }
    Path(f"{base}.json").write_text(json.dumps({**export, "validation": validation}, indent=1))
    fc = DATA / "forecasts"
    fc.mkdir(exist_ok=True)
    newest = sorted(od.glob(f"elite_{season}_gw*.parquet"))[-1]
    if newest.name == Path(f"{base}.parquet").name:
        (fc / "elite_ownership.json").write_text(json.dumps(export, separators=(",", ":")))

    rec.update({"complete": True, "top10k_managers": n_top, "top100k_sample_managers": n_st,
                "minutes": round((time.time() - t0) / 60, 1),
                "validation_one_draw_eo_mae": round(v0["eo"]["mae"], 4),
                "validation_coverage_eo": round(validation["coverage_95"]["eo"], 3)})
    _log(rec)
    pd.set_option("display.width", 160)
    print(json.dumps(summary, indent=1))
    show = out[["web_name", "team", "overall_own", "top10k_own", "top10k_captain", "top10k_eo", "top100k_own",
                "top100k_own_moe", "top100k_eo", "top100k_eo_moe"]].head(20)
    print(show.round(3).to_string())
    print("\nvalidation, first draw (top-10k EO):\n" + val_top.round(3).to_string())
    return 0


def _log(rec):
    with open(DOCS / "fpl_fetch_log.jsonl", "a") as fh:
        fh.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    sys.exit(main())
