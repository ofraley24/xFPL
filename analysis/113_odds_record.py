"""Goals and assists against the betting odds, gameweek by gameweek, for the site's Track record page (display only: no model reads it).

  113_odds_record.py [--buy] [--out <odds_record.json>]

Rows: outfield players who started, with a price and a locked forecast. Our chance is P(event | start) of the last forecast written before
the deadline (the one 29_track_record.py scores); the odds are pipeline/player_odds.py's chances, also given a start, from the last prices
saved before the deadline. --buy fetches missing past prices, 24 h before the deadline, from The Odds API's paid history (about 201 credits
a gameweek; needs a paid month). Responses are cached and never bought twice. Forecasts before GW8 hold no chances of a goal or an assist.
"Error" is the log loss (lower is better); the interval on the difference resamples matches.
The margin was fitted on 2024-25 and 2025-26, so 2026-27 is out of sample for the odds too.
"""
import argparse, importlib.util, json, re, sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "pipeline"))
import player_odds as PO
_s = importlib.util.spec_from_file_location("goal_bias", Path(__file__).with_name("114_goal_bias.py")); GB = importlib.util.module_from_spec(_s); _s.loader.exec_module(GB)
EDGES = [0, .05, .1, .2, 1]     # few and wide: one season so far
FC, RAW = ROOT / "data/forecasts", ROOT / "data/raw/odds_api"
UTC = lambda s: pd.Timestamp(s).tz_convert("UTC") if pd.Timestamp(s).tzinfo else pd.Timestamp(s, tz="UTC")


def forecasts(season, deadlines):
    last = {}
    for p in sorted(FC.glob(f"forecast_{season}_gw*.json")):
        g, s = re.fullmatch(r"forecast_.*_gw(\d+)_(\w+)", p.stem).groups()
        if UTC(s) < deadlines[int(g)]:
            last[int(g)] = p
    return last


def saved():
    """Every saved match response: (time asked, event)."""
    out = []
    for p in sorted([*(RAW / "player").glob("*.json"), *(RAW / "live").glob("2*.json")]):
        out.append((UTC(p.stem.split("_")[0]), json.loads(p.read_text(encoding="utf8"))))
    for p in sorted((RAW / "record").glob("gw*_*.json")):
        j = json.loads(p.read_text(encoding="utf8")); out.append((UTC(j["timestamp"]), j["data"]))
    return [(t, e) for t, e in out if isinstance(e, dict) and e.get("bookmakers")]


def find(f, names, events):
    return [x for x in events if PO.same_club(names[f["home"]], x[1]["home_team"]) and PO.same_club(names[f["away"]], x[1]["away_team"])
            and abs((UTC(x[1]["commence_time"]) - UTC(f["kickoff"])).total_seconds()) < 36 * 3600]


def buy(gw, fx, names, at):
    k, d, stamp = PO.key(), RAW / "record", at.strftime("%Y-%m-%dT%H:%M:%SZ"); d.mkdir(parents=True, exist_ok=True)
    ev, left = PO.ask("/historical/sports/soccer_epl/events", k, date=stamp)
    for f in fx:
        p, e = d / f"gw{gw:02d}_{f['id']}.json", find(f, names, [(None, x) for x in ev["data"]])
        if p.exists() or not e:
            continue
        if left < 500:
            raise SystemExit(f"stopping: {left} credits left")
        j, left = PO.ask(f"/historical/sports/soccer_epl/events/{e[0][1]['id']}/odds", k, date=stamp, regions="us", markets=",".join(PO.MARKETS), oddsFormat="decimal")
        p.write_text(json.dumps(j), encoding="utf8")
    print(f"GW{gw}: bought, {left} credits left")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--buy", action="store_true"); ap.add_argument("--out", default=str(FC / "odds_record.json")); o = ap.parse_args()
    ev = pd.read_csv(ROOT / "data/fpl/fpl_events.csv"); season = ev.season.iloc[0]; dl = {g: UTC(t) for g, t in zip(ev.id, ev.deadline_time)}
    done = set(ev[ev.finished.astype(bool)].id)
    m = pd.read_parquet(ROOT / "data/analysis/master.parquet", columns=["season", "round", "fixture", "element", "position", "started", "goals_scored", "assists"])
    m = m[(m.season == season) & (m.started == 1) & (m.position != "GKP")]
    rows, events = [], saved()
    for gw, path in sorted(forecasts(season, dl).items()):
        if gw not in done or not (m["round"] == gw).any():
            continue
        fc = json.loads(path.read_text(encoding="utf8")); names = {t["id"]: t["name"] for t in fc["teams"]}; fx = [f for f in fc["fixtures"] if f["gw"] == gw]
        prob = {(p["id"], f["fixture"]): f["probs"] for p in fc["players"] for f in p["fixtures"] if f["gw"] == gw and f.get("probs")}
        if not prob:
            print(f"GW{gw}: the forecast holds no chances, skipped"); continue
        before = lambda f: [x for x in find(f, names, events) if x[0] < dl[gw]]
        if o.buy and any(not before(f) for f in fx):
            buy(gw, [f for f in fx if not before(f)], names, dl[gw] - pd.Timedelta(hours=24)); events = saved()
        for f in fx:
            e = before(f)
            if not e:
                print(f"GW{gw}: no prices for {names[f['home']]} v {names[f['away']]}"); continue
            price = PO.chances(max(e, key=lambda x: x[0])[1], PO.squad(fc, f))[0]
            for r in m[(m["round"] == gw) & (m.fixture == f["id"])].itertuples():
                q = prob.get((r.element, f["id"]))
                for c, y in (("g", r.goals_scored), ("a", r.assists)):
                    if q and c in price.get(r.element, {}):
                        rows.append((gw, f["id"], c, q[c], price[r.element][c], float(y > 0)))
    d = pd.DataFrame(rows, columns=["gw", "fixture", "k", "model", "odds", "y"])
    if d.empty:
        raise SystemExit("nothing to score")
    for w in ("model", "odds"):
        p = d[w].clip(0.001, 0.999); d["l_" + w] = -(d.y * np.log(p) + (1 - d.y) * np.log(1 - p))
    line = lambda x: {"n": len(x), "actual": int(x.y.sum()), **{w: {"expected": round(x[w].sum(), 1), "error": round(x["l_" + w].mean(), 4)} for w in ("model", "odds")}}
    out, rng = {"season": season, "generated_utc": pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")}, np.random.default_rng(1)
    for c, name in (("g", "goals"), ("a", "assists")):
        x = d[d.k == c]; s = x.assign(diff=x.l_model - x.l_odds).groupby("fixture")["diff"].agg(["sum", "size"]).to_numpy()
        i = rng.integers(0, len(s), (4000, len(s))); b = s[i, 0].sum(1) / s[i, 1].sum(1)
        out[name] = {"gameweeks": [{"gw": int(g), **line(z)} for g, z in x.groupby("gw")], "overall": {**line(x), "diff": round((x.l_model - x.l_odds).mean(), 4), "diff95": [round(v, 4) for v in np.percentile(b, [2.5, 97.5])]},
                     "bias": {w: GB.bias(x[w], x.y, x.fixture, EDGES, rng) for w in ("model", "odds")}}
    p = Path(o.out); t = p.with_suffix(".tmp"); t.write_text(json.dumps(out, separators=(",", ":")), encoding="utf8"); t.replace(p)
    for name in ("goals", "assists"):
        print(name); [print("  GW", z.get("gw", "all"), z) for z in [*out[name]["gameweeks"], out[name]["overall"]]]


if __name__ == "__main__":
    main()
