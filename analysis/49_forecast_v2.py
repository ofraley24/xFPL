#!/usr/bin/env python3
"""Model v2 as a live forecast. Writes to data/forecasts_v2 (review) unless --live is given; weekly_refresh.py gives it only when
pipeline/live_model.txt says v2 (docs/MODEL_V2_SWITCH.md).

    python analysis/49_forecast_v2.py fit        # once: every component on seasons before 2026-27 -> data/models_v2/
    python analysis/49_forecast_v2.py forecast   # next deadline -> data/forecasts_v2/ (options as 26: --dry-run, --snapshot X, --horizon N;
                                                 --no-odds forces the fallback model;
                                                 --live writes to data/forecasts, which the site shows; --early counts matches FPL
                                                 has finished provisionally and writes to data/forecasts_early: early_forecast.py)
    python analysis/49_forecast_v2.py check      # live input builders against the research inputs v2 was tested on
    python analysis/49_forecast_v2.py odds       # fetch this season's past-match odds (football-data.co.uk)

Same rows, probable XIs, injury flags, team balance, gates and output schema as 26 (its functions are imported, not copied).
Different: 48_xp_model_v2.py (Cfg LIVE), the availability model of research/33, and their extra inputs, all as of the deadline:
  extras()        decayed FPL threat / creativity / influence, ownership and price moves, recent-start counts
  dc_features()   defensive contributions under one definition, 200-day history (48)
  market_rates()  team ratings fitted to the odds of matches ALREADY PLAYED (half-life 30 days), mixed 75:25 with pi ratings
If the newest odds are more than STALE days older than the newest finished match, the model fitted without market ratings is used.
The same happens if the odds cannot be read at all.
xP comes from control variates (48), so each row's simulated distribution is tilted (exponentially, a tiny shift) to that mean.
2026-27 results enter only as player and team history before the deadline; nothing is fitted or scored on them.
"""
import importlib.util
import io
import json
import pickle
import subprocess
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
MODELS, FORECASTS, RES = DATA / "models_v2", DATA / "forecasts_v2", DATA / "research"
SEASON, STALE = "2026-27", 21
EARLY_MISSING = 2     # early forecasts only: played matches that may still lack detailed data (owner's decision 2026-12-27, docs/EARLY_FORECAST.md)
KEY = ["season", "element", "fixture"]


def load_mod(name, path):
    sp = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


F26 = load_mod("f26", "analysis/26_forecast.py")
V = load_mod("v2", "analysis/48_xp_model_v2.py")
T = load_mod("lib_team", "analysis/research/lib_team.py")
A30, X13, B01 = F26.A30, V.X13, V.B01
F26.FORECASTS = FORECASTS          # write() uses this module global: v2 files land in data/forecasts only with --live

ICT = ("threat", "creativity", "influence")
F_COLS = [f"F{hl}_{c}" for hl in (90, 365) for c in ("min", *[p + c for c in ICT for p in ("", "team_")])]
AV_NEW = ["es1", "es3", "es8", "es20", "ea1", "ea3", "ea8", "cs_n", "cs_st", "rk_es3", "rk_es8", "sum_es3", "sum_es8", "own_d3", "dval", "dval4", "tb1"]
AV_STATE = ["es1", "es3", "es8", "es20", "ea1", "ea3", "ea8", "cs_n", "cs_st", "own", "own_d3", "dval", "dval4", "tb1"]
DC = ["dc_y", "D200_num", "D200_min"]


# ------------------------------------------------------------------ inputs as of the deadline
def fpl_columns():
    p = pd.read_csv(DATA / "fpl" / "fpl_player_match.csv", low_memory=False, usecols=KEY + ["kickoff_time", *ICT, "transfers_balance"])
    p["kickoff_time"] = pd.to_datetime(p.kickoff_time, utc=True)
    return p.sort_values("kickoff_time", ascending=False).drop_duplicates(KEY).drop(columns="kickoff_time")


def extras(d, pm):
    """research/05_extra.py and 33_avail_tune.py for any rows: played ones, plus rows still to be played (minutes NaN; at most
    the player's first fixture after the deadline). Index and order of d are kept."""
    x = d[KEY + ["round", "code", "kickoff_time", "was_home", "minutes", "started", "selected", "value"]].copy()
    x["_i"] = np.arange(len(x))
    x = x.merge(pm, on=KEY, how="left", validate="1:1").sort_values(["code", "kickoff_time", "fixture"]).reset_index(drop=True)
    m, team = x.minutes.fillna(0).to_numpy(float), [x.season, x.fixture, x.was_home]
    C = {"min": m}
    for c in ICT:
        v = x[c].fillna(0)
        C[c], C["team_" + c] = v.to_numpy(float), v.groupby(team).transform("sum").to_numpy() * m / 90
    day = ((x.kickoff_time - pd.Timestamp("2010-01-01")).dt.total_seconds() / 86400).to_numpy()
    g = x.groupby(["code", "season", "round"], sort=False)
    same, dt = (g.cumcount() > 0).to_numpy(), (x.kickoff_time - g.kickoff_time.transform("first")).dt.total_seconds() / 86400
    for hl in (90, 365):
        pre, _, _ = B01.decayed_pre(x.code.to_numpy(np.int64), day, np.column_stack(list(C.values())), float(hl))
        for j, c in enumerate(C):
            v = pd.Series(pre[:, j])
            x[f"F{hl}_{c}"] = np.where(same, v.groupby([x.code, x.season, x["round"]]).transform("first") * .5 ** (dt / hl), v)
    # ownership (the previous gameweek's), price and transfer moves by gameweek
    gw = x.groupby(["code", "season", "round"], as_index=False).agg(selected=("selected", "first"), value=("value", "first"), tb=("transfers_balance", "first"))
    tot = gw.groupby(["season", "round"]).selected.transform("sum") / 15
    gw["own"] = gw.selected / tot
    gs = gw.groupby(["code", "season"])
    gw["own_d3"] = np.log(gw.own + .002) - np.log(gs.own.shift(3) + .002)
    gw["dval"] = np.log(gw.value / gs.value.transform("first"))
    gw["dval4"] = np.log(gw.value / gs.value.shift(4))
    gw["tb1"] = gs.tb.shift(1) / tot
    gw[["own_d3", "dval4", "tb1"]] = gw[["own_d3", "dval4", "tb1"]].fillna(0)
    x = x.merge(gw.drop(columns=["selected", "value", "tb"]), on=["code", "season", "round"], how="left")
    # exponentially weighted start / appearance history
    c, st, mi = x.code.to_numpy(), x.started.fillna(0).to_numpy(float), (m > 0).astype(float)
    for h in (1, 3, 8, 20):
        for lab, v in (("es", st), ("ea", mi)):
            if lab == "ea" and h == 20:
                continue
            o, s, n, w = np.zeros(len(x)), 0., 0., .5 ** (1 / h)
            for i in range(len(x)):
                if i == 0 or c[i] != c[i - 1]:
                    s = n = 0.
                o[i] = o[i - 1] if same[i] else s / (n + .3)
                s, n = s * w + v[i], n * w + 1
            x[f"{lab}{h}"] = o
    q = x.assign(_s=st).groupby(["code", "season"])
    x["cs_n"] = q.cumcount().astype(float)
    x["cs_st"] = (q._s.cumsum() - st) / (x.cs_n + 1)
    x.loc[same, ["cs_n", "cs_st"]] = np.nan
    x[["cs_n", "cs_st"]] = x[["cs_n", "cs_st"]].ffill()
    x = x.sort_values("_i")
    out = x[F_COLS + AV_STATE]
    out.index = d.index
    return out


def squad_ranks(d):
    g = [d.season, d.fixture, d.was_home, d.position]
    out = {}
    for k in ("es3", "es8"):
        out["rk_" + k] = d[k].groupby(g).rank(ascending=False, method="average")
        out["sum_" + k] = d[k].groupby(g).transform("sum")
    return pd.DataFrame(out, index=d.index)


def avail_design(d):
    """Columns in the order of research/33 (X2)."""
    X = [A30.design(d)[A30.design_columns()], d[AV_NEW].fillna(0).add_prefix("n_"),
         pd.DataFrame({"b": d.own, "r": d.opp_rest_days.fillna(7).clip(upper=20), "ng": d.next_gap_days.fillna(7).clip(upper=20)}),
         d[["xg_for_pi", "xg_against_pi", "L180_log", "L540_log", "us_days_log"]].astype(float)]
    return pd.concat(X, axis=1)


def odds_file():
    f = sorted((DATA / "raw" / "football_data").glob("E0_2627_*.csv"))
    return f[-1] if f else DATA / "external" / "odds" / "football-data" / "E0_2627.csv"


def fetch_odds():
    import requests
    t = requests.get("https://www.football-data.co.uk/mmz4281/2627/E0.csv", headers={"User-Agent": "research-script"}, timeout=60)
    t.raise_for_status()
    assert t.text.lstrip("\ufeffï»¿").startswith("Div,Date") and "AvgH" in t.text[:3000], "not a football-data EPL file"
    o = pd.read_csv(io.StringIO(t.content.decode("latin-1")))
    need = ["AvgH", "AvgD", "AvgA", "Avg>2.5", "Avg<2.5", "AvgCH", "AvgCD", "AvgCA", "AvgC>2.5", "AvgC<2.5"]
    v = o[need].astype(float)      # raises if a column is missing or not numeric
    prev = pd.read_csv(odds_file(), encoding="latin-1").dropna(subset=["HomeTeam"])
    assert len(o) >= len(prev) and ((v > 1) | v.isna()).all().all(), "fewer matches than the saved file, or impossible odds"
    out = DATA / "raw" / "football_data" / f"E0_2627_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(t.content)
    print("wrote", out)


def season_matches(fixtures, rounds, deadline):
    """This season's matches in lib_team's layout: odds-implied means for played ones, `deadline` on the ones to predict."""
    tx = pd.read_csv(DATA / "crosswalk" / "team_crosswalk.csv")
    name = tx[tx.season == SEASON].set_index("fpl_team_id").us_team
    o = pd.read_csv(odds_file(), encoding="latin-1").dropna(subset=["HomeTeam"])
    o["home_team"], o["away_team"] = o.HomeTeam.replace(T.NAME), o.AwayTeam.replace(T.NAME)
    assert set(o.home_team) <= set(name), f"odds team names not in the crosswalk: {sorted(set(o.home_team) - set(name))}"
    for tag, c in (("pre", ["AvgH", "AvgD", "AvgA", "Avg>2.5", "Avg<2.5"]), ("close", ["AvgCH", "AvgCD", "AvgCA", "AvgC>2.5", "AvgC<2.5"])):
        X = 1 / o[c].astype(float)
        ok = X.notna().all(axis=1).to_numpy()
        o[f"{tag}_h"] = o[f"{tag}_a"] = np.nan
        if ok.any():
            o.loc[ok, [f"{tag}_h", f"{tag}_a"]] = T.implied(np.c_[X.iloc[:, :3].div(X.iloc[:, :3].sum(axis=1), axis=0), X.iloc[:, 3:].div(X.iloc[:, 3:].sum(axis=1), axis=0)][ok])
    f = pd.DataFrame([x for x in fixtures if x["event"]])
    m = pd.DataFrame({"season": SEASON, "fixture": f["id"], "home_team": f.team_h.map(name), "away_team": f.team_a.map(name),
                      "t": pd.to_datetime(f.kickoff_time, utc=True).dt.tz_localize(None), "finished": f.finished, "bcd": False,
                      "deadline": np.where(~f.finished & f.event.isin(rounds), np.datetime64(deadline), np.datetime64("NaT"))})
    m = m.merge(o[["home_team", "away_team", "pre_h", "pre_a", "close_h", "close_a"]], on=["home_team", "away_team"], how="left", validate="1:1")
    m.loc[~m.finished, ["pre_h", "pre_a", "close_h", "close_a"]] = np.nan      # never the odds of a match still to be played
    return m


def market_rates(m):
    """(home, away) goal rates for rows of m with a deadline; settings of research/11 'mk30'."""
    return T.fit_predict(m, m.close_h.fillna(m.pre_h), m.close_a.fillna(m.pre_a), hl=30, tau_a=.35, tau_d=.35, break_f=1, k_obs=20)


def mixed(pi, mk, w=.25):
    return np.exp(w * np.log(pi) + (1 - w) * np.log(mk))


def match_rates(d, fixtures, rounds, deadline):
    """Goal rates for the rows of d: pi ratings mixed with ratings from the odds of finished matches. Also how many days the
    newest odds are behind the newest finished match."""
    cm = season_matches(fixtures, rounds, deadline)
    past = pd.read_parquet(MODELS / "matches_to_2025-26.parquet").assign(deadline=pd.NaT)
    with_odds = cm.finished & cm.pre_h.fillna(cm.close_h).notna()
    lag = (cm[cm.finished].t.max() - cm[with_odds].t.max()) / pd.Timedelta(days=1) if with_odds.any() else np.inf
    am = pd.concat([past, cm], ignore_index=True)
    am["deadline"] = pd.to_datetime(am.deadline)
    L = market_rates(am)
    k = am.deadline.notna().to_numpy()
    mk = {(f, h): (x, y) if h else (y, x) for f, x, y in zip(am.fixture[k].astype(int), L[k, 0], L[k, 1]) for h in (True, False)}
    mk = np.array([mk[(f, bool(h))] for f, h in zip(d.fixture, d.was_home)])
    note = f"match odds: {odds_file().name}, {int(with_odds.sum())} of {int(cm.finished.sum())} finished matches, newest {lag:.0f} days behind"
    return mixed(d.xg_for_pi, mk[:, 0]), mixed(d.xg_against_pi, mk[:, 1]), lag, note


# ------------------------------------------------------------------ fit (seasons before 2026-27 only)
def training_rows():
    d = X13.load("2025-26")
    d = d[d.position.isin(A30.POS)].sort_values(["code", "kickoff_time", "fixture"]).reset_index(drop=True)
    d = pd.concat([d, extras(d, fpl_columns()), V.dc_features(d, pd.read_parquet(MODELS / "dc_history.parquet"))], axis=1)
    return pd.concat([d, squad_ranks(d)], axis=1)


FP_COLS = KEY + ["minutes", "started"] + F_COLS + AV_NEW + ["own"] + DC


def fit_avail(d):
    X, y = avail_design(d), A30.classes(d)
    return [HistGradientBoostingClassifier(max_iter=it, learning_rate=lr, max_leaf_nodes=lv, min_samples_leaf=ms, l2_regularization=l2,
                                           random_state=k, max_bins=128).fit(X, y)
            for k, it, lr, lv, ms, l2 in ((1, 220, .05, 16, 200, 5), (2, 350, .035, 10, 300, 10), (3, 250, .05, 8, 400, 20))]


def horizon_recal():
    """Recalibration for h >= 2 (as 30's plan E): out-of-sample predictions of 2019-20..2025-26 made at deadline t scored at t + h - 1."""
    s = ["2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]
    p = pd.concat([pd.read_parquet(RES / f"avail2_{t}.parquet") for t in s])
    m = pd.read_parquet(DATA / "analysis" / "master.parquet", columns=KEY + ["code", "round", "minutes", "started"])
    d = m[m.season.isin(s)].merge(p, on=KEY)
    d["y"] = A30.classes(d)
    P0 = d.drop_duplicates(["season", "code", "round"])[["season", "code", "round", "none", "start", "sub"]].rename(columns={"round": "r0", "none": "p_none", "start": "p_start", "sub": "p_sub"})
    ll = lambda P, y: -np.log(np.clip(P[np.arange(len(y)), y], 1e-9, 1)).mean()
    out, rep = {}, []
    for h in range(2, 9):
        q = d[["season", "code", "round", "y"]].assign(r0=lambda x: x["round"] - h + 1).merge(P0, on=["season", "code", "r0"])
        a = b = n = 0
        for t in s[1:]:                                   # walk-forward check
            tr, te = q[q.season < t], q[q.season == t]
            R = A30.fit_recal(tr).predict_proba(A30.recal_x(te))
            a, b, n = a + ll(te[["p_none", "p_start", "p_sub"]].to_numpy(), te.y.to_numpy()) * len(te), b + ll(R, te.y.to_numpy()) * len(te), n + len(te)
        rep.append((h, round(a / n, 4), round(b / n, 4)))
        if b < a:
            out[h] = A30.fit_recal(q)
    print("horizon recalibration, walk-forward log loss (h, raw, recalibrated):", rep)
    return out, rep


def fit():
    MODELS.mkdir(parents=True, exist_ok=True)
    d = training_rows()
    assert d.season.max() == "2025-26"
    lam = pd.read_parquet(RES / "extra.parquet", columns=KEY + ["lam_f", "lam_a"])
    d = d.merge(lam, on=KEY, how="left", validate="1:1")
    H = pd.read_parquet(RES / "split_half.parquet")
    assert H.season.max() == 2025 and d.lam_f.notna().all()
    commit = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    meta = {"season": SEASON, "code_commit": commit + "+uncommitted", "created_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds"),
            "train_hash": X13.frame_hash(d[FP_COLS]), "fingerprint": X13.frame_fingerprint(d[FP_COLS]), "n_train": len(d)}
    T.matches().to_parquet(MODELS / "matches_to_2025-26.parquet")
    app = d[d.minutes > 0].reset_index(drop=True)
    for tag, cfg, idx in (("v2", V.LIVE, "v2"), ("v2_nolam", V.LIVE_NOLAM, "v2_nolam")):
        pool = pd.concat([pd.read_parquet(f) for t in range(2019, 2026) if (f := RES / f"idx_{idx}_{t}-{(t + 1) % 100:02d}.parquet").exists()])
        M = {**V.fit_season(app, SEASON, H, cfg, pool), **meta, "tag": tag, "pool_seasons": sorted(pool.season.unique()), "cfg": asdict(cfg)}
        pickle.dump(M, open(MODELS / f"{tag}_{SEASON}.pkl", "wb"), protocol=5)
        print("fitted", tag, "calibration pool", M["pool_seasons"][0], "-", M["pool_seasons"][-1], len(pool), flush=True)
    recal, rep = horizon_recal()
    pickle.dump({"models": fit_avail(d), "recal": recal, "recal_check": rep, "columns": list(avail_design(d.head(5)).columns), **meta},
                open(MODELS / f"availability_{SEASON}.pkl", "wb"), protocol=5)
    print(f"fitted availability on {len(d):,} rows; saved to {MODELS}")


# ------------------------------------------------------------------ forecast
def tilt(pmf, xp):
    """Exponential tilt of each row's distribution so that its mean equals xp."""
    P, g = np.stack(pmf).astype(float), np.arange(X13.PMF_LO, X13.PMF_HI + 1.)
    th = np.zeros(len(P))
    for _ in range(50):
        Q = P * np.exp(th[:, None] * g)
        Q /= Q.sum(1, keepdims=True)
        mu = Q @ g
        d = (xp - mu) / np.maximum(Q @ g ** 2 - mu ** 2, 1e-6)
        th += np.clip(d, -.2, .2)
        if np.abs(d).max() < 1e-10:
            break
    return Q, P @ g


def tilted(r):
    Q, mc = tilt(r.pmf, r.xp.to_numpy())
    r, g = r.copy(), np.arange(X13.PMF_LO, X13.PMF_HI + 1)
    r["pmf"] = list(Q)
    for q in (2, 5, 10):
        r[f"p_ge{q}"] = Q[:, g >= q].sum(1)
    return r, np.abs(r.xp.to_numpy() - mc)


def simulate(M, S, rng, J=40):
    te = S.drop(columns=["fixture"]).rename(columns={"sim_fixture": "fixture"})
    return V.predict_rows(M, te, rng, J=J, R=25, want_pmf=True)


def forecast(args):
    H = int(args[args.index("--horizon") + 1]) if "--horizon" in args else 8
    dry, live, early = "--dry-run" in args, "--live" in args, "--early" in args
    assert not (live and early), "an early forecast never goes to data/forecasts"
    snap, boot, fixtures = F26.latest_snapshot(args[args.index("--snapshot") + 1] if "--snapshot" in args else None)
    if early:      # mid-gameweek FPL marks a played match finished_provisional only; every gate below then covers those matches too
        fixtures = [{**f, "finished": bool(f["finished"] or f["finished_provisional"])} for f in fixtures]
    ev = pd.DataFrame(boot["events"])
    ev["deadline"] = pd.to_datetime(ev.deadline_time, utc=True).dt.tz_localize(None)
    now = pd.Timestamp(datetime.now(timezone.utc)).tz_localize(None)
    nxt = ev[ev.deadline > now].sort_values("deadline").iloc[0]
    t, deadline = int(nxt.id), nxt.deadline
    rounds = list(range(t, min(t + H - 1, int(ev.id.max())) + 1))
    season = pd.read_csv(DATA / "fpl" / "fpl_events.csv").season.iloc[0]
    assert season == SEASON, "v2 models are fitted for 2026-27"
    gates = []

    def gate(name, ok, detail=""):
        gates.append((name, bool(ok), detail))
        print(("PASS " if ok else "FAIL ") + name + ("  " + detail if detail else ""), flush=True)

    snap_t = pd.Timestamp(datetime.strptime(snap.name, "%Y%m%dT%H%M%SZ"))
    print(f"model v2, {'LIVE' if live else 'early' if early else 'review'} run\nsnapshot {snap.name}; next deadline GW{t} {deadline} UTC; gameweeks {rounds[0]}-{rounds[-1]}")
    gate("G1 deadline not passed, snapshot before it", now < deadline and snap_t < deadline, f"now {now:%Y-%m-%d %H:%M} UTC")

    # ---- G2, G3: data current and features rebuilt exactly (as 26)
    fx = pd.DataFrame(fixtures)
    done = set(fx[fx.finished].id)
    pm = pd.read_csv(DATA / "fpl" / "fpl_player_match.csv", low_memory=False,
                     usecols=["season", "round", "element", "code", "position", "fixture", "was_home", "minutes", "value", "selected",
                              "kickoff_time", "fixture_finished"])
    cur = pm[pm.season == season]
    in_tables = set(cur[cur.fixture_finished.astype(bool)].fixture)
    gate("G2 FPL tables include every finished fixture", done <= in_tables, f"missing {sorted(done - in_tables)[:10]}")
    rt = pd.read_csv(F26.RATINGS / "fpl_team_fixture_ratings.csv")
    rt["was_home"] = rt.was_home.astype(str).eq("True")
    stale = done & set(rt[(rt.season == season) & rt.is_prediction].fixture)
    if early:
        gate(f"G2 (early) at most {EARLY_MISSING} finished fixtures not yet rated", len(stale) <= EARLY_MISSING, f"not rated yet: {sorted(stale)[:10]}")
    else:
        gate("G2 every finished fixture rated from a deadline snapshot", not stale, f"rated from current state: {sorted(stale)[:10]}")
    fin = pm[pm.position.isin(list(F26.POS.values())) & pm.fixture_finished.astype(bool)]
    ph = F26.placeholders(boot, fixtures, season, rounds)
    us = F26.M12.understat_post_states()
    allm = F26.M12.build(F26.M06.build(pd.concat([fin, ph], ignore_index=True)), us)
    master = pd.read_parquet(DATA / "analysis" / "master.parquet")
    a_ = allm[allm.minutes.notna()].sort_values(KEY).reset_index(drop=True).drop(columns="row_id")
    b_ = master.sort_values(KEY).reset_index(drop=True)[a_.columns]
    probs = F26.R21.compare(a_, b_, "finished rows")
    gate("G3 finished rows rebuilt here equal master.parquet", not probs, f"{len(a_):,} vs {len(b_):,} rows" + "; ".join([""] + probs[:3]))
    dl = allm.loc[(allm.season == season) & (allm["round"] == t), "deadline"].iloc[0]
    gate("G3 deadline used for the features = FPL's published deadline", dl == deadline, f"{dl} vs {deadline}")

    # ---- rows of the window, as 26
    full = X13.load(season)
    lg = F26.league_yellow_at(full, deadline)
    m = allm[allm.season == season].merge(rt[["season", "fixture", "was_home", "fpl_team_id"]].rename(columns={"fpl_team_id": "team_id"}),
                                          on=["season", "fixture", "was_home"], how="left")
    ra = rt[(rt.season == season) & rt.event.isin(rounds)].assign(asof_round=t)
    d = F26.H22.season_rows(m, rt[rt.season == season], ra, season, H, us, rounds=[t])
    d = d[d.minutes.isna()].reset_index(drop=True)
    want, got = ph[["element", "fixture"]].drop_duplicates(), d[["element", "fixture"]].drop_duplicates()
    miss = want.merge(got, how="left", indicator=True).query("_merge == 'left_only'")
    gate("G5 every registered player has every fixture of his team in the window", miss.empty, f"{len(got):,} of {len(want):,}")
    gate("G5 team ratings present for every row", d.xg_for_pi.notna().all())
    d = X13.prepare(d, pd.Series({deadline: lg}))

    # ---- v2 inputs: state at the deadline from each player's first fixture after it, decayed on to later fixtures
    hist = full[full.position.isin(A30.POS)]
    anc = allm[(allm.season == season) & allm.minutes.isna()].sort_values(["kickoff_time", "fixture"]).drop_duplicates("element").assign(round=t)
    base = pd.concat([hist, anc[[c for c in anc if c in hist.columns]]], ignore_index=True)
    E = pd.concat([base[KEY + ["round", "kickoff_time", "minutes", "position", "was_home"]], extras(base, fpl_columns()),
                   V.dc_features(base, pd.read_parquet(MODELS / "dc_history.parquet"))], axis=1)
    old = E.season < season
    models = {k: pickle.load(open(MODELS / f"{k}_{season}.pkl", "rb")) for k in ("v2", "v2_nolam", "availability")}
    tr = E[old]
    tr = pd.concat([tr.assign(started=base.started[old]), squad_ranks(tr)], axis=1)
    tr = tr.assign(_c=base.code[old]).sort_values(["_c", "kickoff_time", "fixture"]).reset_index(drop=True)[FP_COLS]
    tr = tr.astype({"minutes": "int64", "started": "int64"})      # the unplayed rows above made these float; values are unchanged
    same, why = X13.fingerprint_equal(models["v2"]["fingerprint"], X13.frame_fingerprint(tr))
    gate("G4 saved v2 models' training inputs unchanged", same, f"{len(tr):,} rows; fitted {models['v2']['created_utc']}" + (f"; {why}" if why else ""))
    S0 = E[~old & E.minutes.isna()].set_index("element")
    assert S0.index.is_unique and set(d.element) <= set(S0.index)
    j = S0.loc[d.element]
    days = (d.kickoff_time.to_numpy() - j.kickoff_time.to_numpy()) / np.timedelta64(1, "D")
    for c in F_COLS + ["D200_num", "D200_min"]:
        d[c] = j[c].to_numpy() * .5 ** (days / float(c[1:].split("_")[0]))
    for c in AV_STATE:
        d[c] = j[c].to_numpy()
    d = pd.concat([d, squad_ranks(d)], axis=1)

    # ---- team rates
    d["lam_f"], d["lam_a"], fresh = d.xg_for_pi, d.xg_against_pi, False
    if "--no-odds" not in args:
        try:
            lf, la, lag, note = match_rates(d, fixtures, rounds, deadline)
            print(note)
            if lag <= STALE:
                d["lam_f"], d["lam_a"], fresh = lf, la, True
        except Exception as e:  # noqa: BLE001  (a changed odds file must not stop the forecast)
            print(f"match odds unusable, model without them: {type(e).__name__}: {e}")
    M = models["v2" if fresh else "v2_nolam"]
    M["cfg"] = V.Cfg(**M["cfg"])
    print(f"model {M['tag']}")
    r = np.log(d.lam_f / d.xg_for_pi)
    gate("G5 market-adjusted team rates finite and near the pi ratings", bool(np.isfinite(r).all() and r.abs().max() < .8),
         f"log ratio mean {r.mean():+.3f}, max abs {r.abs().max():.3f}")
    glm_x = sorted({c for s in X13.GLM_SPECS.values() for c in s["x"]} - set(X13.EB_COLS) - {"log_fr_pen", "log_yel90", "log_red90", "log_sv90"})
    gate("G5 model inputs finite", np.isfinite(d[glm_x + F_COLS + AV_STATE + ["D200_num", "D200_min"]].to_numpy(float)).all())

    # ---- given a start
    el = pd.DataFrame(boot["elements"]).set_index("id")
    cop = el.chance_of_playing_next_round
    avail = (~el.status.isin(["i", "s", "u"])) & (cop.isna() | (cop >= 50))
    S = F26.match_sets(d, avail)
    seed = X13.SEED + int(deadline.timestamp()) % 1_000_000
    print(f"simulating {len(S):,} rows ...", flush=True)
    S["sub"] = 0.
    res = simulate(M, S, np.random.default_rng(seed)).drop(columns=["ehat_goal_open", "ehat_assist"])
    o = pd.concat([S[["row", "focal", "in_xi"]], res], axis=1)
    o = o[o.focal].set_index("row").sort_index()
    o, shift = tilted(o)
    out = d.join(o.drop(columns="focal"))
    gate("G6 one prediction per player-fixture", out.xp.notna().all() and len(out) == len(d), f"{len(out):,} rows")
    gate("G6 xP finite and within [0, 25]", bool(np.isfinite(out.xp).all() and out.xp.between(0, 25).all()), f"range {out.xp.min():.2f}-{out.xp.max():.2f}")
    gate("G6 distributions: mean equals xP, shift from the raw simulation small",
         bool(np.allclose(np.stack(out.pmf) @ np.arange(X13.PMF_LO, X13.PMF_HI + 1), out.xp, atol=1e-4) and shift.max() < .6), f"max shift {shift.max():.3f}, mean {shift.mean():.3f}")
    dcs = out.p_cs - out.e_cs
    gate("G6 clean sheets: closed form agrees with the simulated ones", abs(dcs.mean()) < .005 and dcs.abs().max() < .08, f"mean diff {dcs.mean():+.4f}, max {dcs.abs().max():.3f}")
    mx = out[out.in_xi.astype(bool)].xp.mean()
    gate("G6 mean xP of probable starters within [2.5, 4.5]", 2.5 <= mx <= 4.5, f"{mx:.3f}")

    # ---- availability: features frozen at the deadline, recalibrated by horizon, then flags and team balance as 26
    A = models["availability"]
    z = A30.freeze_clock(d)
    first = z.sort_values("horizon").drop_duplicates("element").set_index("element")
    for c in ("L180_log", "L540_log", "us_days_log"):
        z[c] = first[c].loc[z.element].to_numpy()
    X = avail_design(z)
    assert list(X.columns) == A["columns"]
    P = sum(q.predict_proba(X) for q in A["models"]) / len(A["models"])
    for h in np.unique(z.horizon):
        k = (z.horizon == h).to_numpy()
        P[k] = A30.apply_recal(A["recal"], P[k], int(h))
    for i, c in enumerate(("p_none", "p_start", "p_sub")):
        out[c] = out[c + "_model"] = P[:, i]
    raw = out[out["round"] == t].groupby(["fixture", "was_home"]).p_start.sum()
    out = F26.apply_flags(out, el, snap_t, t)
    n_sub = F26.sub_target(master, season)
    out = F26.balance(out, t, n_sub)
    s1, s2 = F26.team_sums(out, t)
    gate("G7 next gameweek: P(start) sums to 11 and P(sub) to the five-substitute mean", bool(np.allclose(s1, 11, atol=1e-6) and np.allclose(s2, n_sub, atol=1e-6)),
         f"target {n_sub:.3f}; before flags and balance P(start) summed to {raw.min():.2f}-{raw.max():.2f}")
    pr = out[["p_none", "p_start", "p_sub"]]
    gate("G7 probabilities valid", bool(np.allclose(pr.sum(1), 1) and (pr.to_numpy() >= -1e-12).all()))
    ps_xi = out[out.in_xi.astype(bool) & (out["round"] == t)].p_start.mean()
    gate("G7 mean P(start) of probable starters (next gameweek) within [0.6, 0.97]", .6 <= ps_xi <= .97, f"{ps_xi:.3f}")

    # ---- given a substitute appearance
    S2 = F26.match_sets(d, avail, every=True)
    S2["sub"] = S2.focal.astype(float)
    print(f"simulating {len(S2):,} rows in substitute copies ...", flush=True)
    res2 = simulate(M, S2, np.random.default_rng(seed + 1), J=10)
    s = pd.concat([S2[["row", "focal"]], res2], axis=1)
    s = s[s.focal].set_index("row").sort_index()
    gate("G8 one substitute prediction per player-fixture", s.index.is_unique and len(s) == len(out))
    s, _ = tilted(s)
    out["xp_sub"], out["pmf_sub"], out["e_minutes_sub"] = s.xp, s.pmf, s.e_minutes
    for c in ["p_g1", "p_a1", "e_cs", "p_cs", "e_dc", "p_b1", "p_sv1", "e_yellow"]:
        out[f"{c}_sub"] = s[c]
    out, ok = F26.mixture(out)
    gate("G8 mixture distribution consistent with the full expectation", ok)
    gate("G8 xP given a substitute appearance within [0, 6]", bool(out.xp_sub.between(0, 6).all()), f"range {out.xp_sub.min():.2f}-{out.xp_sub.max():.2f}")
    passed = all(g[1] for g in gates)
    print(f"\n{sum(g[1] for g in gates)}/{len(gates)} gates passed")
    if dry or not passed:
        print("dry run: nothing written" if passed else "GATES FAILED: nothing written")
        sys.exit(0 if passed else 1)
    if live:
        F26.FORECASTS = DATA / "forecasts"
        same = F26.FORECASTS / f"forecast_{season}_gw{t:02d}_{snap.name}.json"
        if same.exists() and not json.loads(same.read_text(encoding="utf-8"))["model"]["tag"].startswith("v2"):
            sys.exit(f"{same.name} is an archived forecast of another model: take a new snapshot (weekly_refresh.py --fresh-snapshot)")
    if early:
        F26.FORECASTS = DATA / "forecasts_early"
    if M["cfg"].lam:      # the file's expected goals per fixture are the rates the model used
        out = out.assign(xg_for_pi=out.lam_f, xg_against_pi=out.lam_a)
    F26.write(out, el, boot, fixtures, season, t, deadline, rounds, snap.name, M, gates, n_sub)


# ------------------------------------------------------------------ check: live builders against the research inputs
def check():
    d = training_rows()
    e = pd.read_parquet(RES / "extra.parquet")
    j = d[KEY + F_COLS + ["own", "own_d3", "dval", "dval4", "tb1"]].merge(e, on=KEY, suffixes=("", "_r"), validate="1:1")
    assert len(j) == len(d)
    bad = [c for c in F_COLS + ["own", "own_d3", "dval", "dval4", "tb1"] if not np.allclose(j[c], j[c + "_r"], rtol=1e-9, atol=1e-9, equal_nan=True)]
    print(f"extras against research/extra.parquet: {len(j):,} rows, columns that differ: {bad or 'none'}")
    ap = pd.read_parquet(RES / "apps.parquet", columns=KEY)
    print(f"appearance rows: {int((d.minutes > 0).sum()):,} here, {len(ap):,} in research")
    # one past deadline rebuilt as if live: rows of 2025-26 GW20 with the later results removed
    ts, t = "2025-26", 20
    x = d[(d.season < ts) | ((d.season == ts) & (d["round"] <= t))].copy()
    fut = ((x.season == ts) & (x["round"] == t)).to_numpy()
    pm, hist = fpl_columns(), pd.read_parquet(MODELS / "dc_history.parquet")
    x.loc[fut, ["minutes", "started", "clearances_blocks_interceptions", "tackles", "recoveries"]] = np.nan
    pm2 = pm.merge(x.loc[fut, KEY], on=KEY, how="left", indicator=True)
    pm2.loc[pm2._merge == "both", [*ICT, "transfers_balance"]] = np.nan
    z = pd.concat([extras(x[[c for c in x if c not in F_COLS + AV_STATE]], pm2.drop(columns="_merge")), V.dc_features(x, hist)[DC[1:]]], axis=1)[fut]
    w = [c for c in z if not np.allclose(z[c].to_numpy(float), x.loc[fut, c].to_numpy(float), rtol=1e-9, atol=1e-9, equal_nan=True)]
    print(f"2025-26 GW20 with its outcomes blanked ({fut.sum()} rows): inputs that change: {w or 'none'}")
    mt = T.matches()
    dlx = mt[(mt.season == ts) & (mt["deadline"] == mt[(mt.season == ts) & (mt["round"] == t)].deadline.iloc[0])]
    mm = mt.assign(deadline=mt.deadline.where(mt.index.isin(dlx.index)))
    mm.loc[mm.t >= dlx.deadline.iloc[0], ["close_h", "close_a", "pre_h", "pre_a"]] = np.nan
    L = market_rates(mm)[dlx.index]
    r = e[(e.season == ts) & e.fixture.isin(dlx.fixture)].merge(d[KEY + ["was_home"]], on=KEY).drop_duplicates(["fixture", "was_home"])
    r = r[r.was_home.astype(bool)].set_index("fixture").loc[dlx.fixture.astype(int)]
    print(f"market-adjusted rates for that deadline: max relative difference {np.abs(mixed(dlx.pi_h.to_numpy(), L[:, 0]) / r.lam_f.to_numpy() - 1).max():.2e}")


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"fit": fit, "odds": fetch_odds, "check": check, "forecast": lambda: forecast(sys.argv[2:])}.get(cmd, lambda: print(__doc__))()
