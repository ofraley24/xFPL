#!/usr/bin/env python3
"""LIVE from gameweek 18 of 2026-27: the published "version 2" = v4 with new inputs to the defcon and yellow-card models (docs/MODEL_V4DC.md).
Run by pipeline/v3_review.py with --live; if it fails, 57_forecast_v4.py makes plain v4. Evidence: docs/SUBMODELS_RESULTS.md.

    python analysis/61_forecast_v4dc.py fit        # once a season, seasons before 2026-27 -> data/models_v4dc/
    python analysis/61_forecast_v4dc.py check      # each season fitted on the earlier ones; live inputs against training inputs
    python analysis/61_forecast_v4dc.py forecast [--live] [57's options: --dry-run, --snapshot X, --version last|24, --no-own-odds]
          --live writes to data/forecasts_v4, where publish_v4.py takes it from; without it to data/forecasts_v4dc
    Set OMP_NUM_THREADS=2 for fit and check: more threads are far slower when something else is running.

57_forecast_v4.py runs unchanged with all its gates; only the defcon and yellow-card parts of the points model are replaced. New inputs:
  volume  forecast defensive actions of the player's team in this match: team attack x opponent defence model per action type (half-life 200 days)
  seen    his team's actions in the matches behind his own 200-day rate (same decay and minutes weights)
          both by position group: defenders count clearances, blocks, interceptions and tackles; midfielders and forwards recoveries too
  yf      forecast yellow cards of his team in this match (same method, half-life 400 days)
A failed gate writes nothing.
"""
import importlib.util
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT, FORECASTS = ROOT / "data" / "models_v4dc", ROOT / "data" / "forecasts_v4dc"
sys.path.insert(0, str(ROOT / "pipeline"))
sp = importlib.util.spec_from_file_location("f57", ROOT / "analysis" / "57_forecast_v4.py")
F57 = importlib.util.module_from_spec(sp)
sp.loader.exec_module(F57)
F49, F26, SEASON = F57.F49, F57.F26, F57.SEASON
V, T, KEY = F49.V, F49.T, ["season", "element", "fixture"]
ACT = ("cbi", "tk", "rc")                 # clearances + blocks + interceptions, tackles, recoveries
MATCH = ["season", "fixture", "home_team", "away_team", "t", "deadline", "bcd"]
SHRINK = 5 * 90                           # minutes of league-average volume added to `seen`
DESIGN0 = V.dc_design                     # 48's design; replaced only inside forecast() and score()


# ------------------------------------------------------------------ team volumes
def counts(pm, hist):
    """Outfield defensive actions per side of each match (home_cbi, ... ), scaled up if a few players lack counts; missing below 85% coverage.
    pm: one row per player appearance with FPL's counts; hist: counts under today's definitions up to 2024-25."""
    q = pm[(pm.minutes > 0) & (pm.position != "GKP")].merge(hist.rename(columns={"cbi": "h1", "tackles": "h2", "recoveries": "h3"}), on=KEY, how="left", validate="1:1")
    new = q.season >= "2025-26"
    for c, f, h in zip(ACT, ("clearances_blocks_interceptions", "tackles", "recoveries"), ("h1", "h2", "h3")):
        q[c] = np.where(new, q[f], q[h])
    ok = q[list(ACT)].notna()
    ok["cbi"] = ok["tk"] = ok.cbi & ok.tk
    g = [q.season, q.fixture, q.was_home]
    s, n = q[list(ACT)].groupby(g).sum(), ok.groupby(g).mean()
    w = s.where(n > .85) / n.clip(lower=.5)
    w = w.reset_index()
    w["side"] = np.where(w.was_home, "home", "away")
    w = w.pivot(index=["season", "fixture"], columns="side", values=list(ACT))
    w.columns = [f"{b}_{a}" for a, b in w.columns]
    return w.reset_index()


def yellows(pm):
    """Yellow cards per side of each match, from FPL's own counts."""
    w = pm[pm.minutes > 0].groupby(["season", "fixture", "was_home"]).yellow_cards.sum().unstack("was_home")
    return w.rename(columns={True: "home_yc", False: "away_yc"}).reset_index()


def appearances():
    c = KEY + ["yellow_cards", "position", "was_home", "minutes", "clearances_blocks_interceptions", "tackles", "recoveries", "kickoff_time"]
    p = pd.read_csv(ROOT / "data" / "fpl" / "fpl_player_match.csv", low_memory=False, usecols=c)
    p["was_home"] = p.was_home.astype(str).eq("True")
    return p.sort_values("kickoff_time", ascending=False).drop_duplicates(KEY).drop(columns="kickoff_time")


def scales(m):
    """Mean and information per match of each action type, from seasons before 2019-20."""
    out, k = {}, m.season < "2019-20"
    for c in (*ACT, "yc"):
        v = np.r_[m.loc[k, f"home_{c}"], m.loc[k, f"away_{c}"]]
        out[c] = (float(np.nanmean(v)), float(np.nanmean(v) ** 2 / np.nanvar(v)))
    return out


def volumes(m, sc):
    """Forecast actions per side for every match of m with a deadline, from matches kicked off before that deadline."""
    r = m[["season", "fixture"]].copy()
    for c in (*ACT, "yc"):
        a, b = (m[f"{s}_{c}"].to_numpy(float).copy() for s in ("home", "away"))
        bad = np.isnan(a) | np.isnan(b)
        a[bad] = b[bad] = np.nan
        mu, info = sc[c]
        L = T.fit_predict(m, a * 1.35 / mu, b * 1.35 / mu, hl=400 if c == "yc" else 200, tau_a=.25, tau_d=.25, break_f=.8, prom=(0., 0.), k_obs=info / 1.35, h0=.1) * mu / 1.35
        r[f"home_{c}"], r[f"away_{c}"] = L[:, 0], L[:, 1]
    return r


def by_side(m, tag):
    m = m[m.fixture.notna()]
    f = lambda s, h: pd.DataFrame({"season": m.season, "fixture": m.fixture.astype(int), "was_home": h, **{f"{tag}_{c}": m[f"{s}_{c}"] for c in (*ACT, "yc")}})
    return pd.concat([f("home", True), f("away", False)], ignore_index=True)


def own_volume(d, tag):
    """The actions that count for the player's position."""
    return d[f"{tag}_cbi"] + d[f"{tag}_tk"] + np.where(d.position == "DEF", 0., d[f"{tag}_rc"])


# ------------------------------------------------------------------ player side
def seen(d, side):
    """Decayed team volume x minutes, and minutes, behind each player's 200-day rate, as of the gameweek's deadline.
    d: rows with dc_y (missing = not played or not recorded); side: by_side(actual volumes)."""
    x = d[["season", "fixture", "code", "round", "position", "kickoff_time", "minutes", "was_home", "dc_y"]].copy()
    x["_i"] = np.arange(len(x))
    x["was_home"] = x.was_home.astype(bool)
    x = x.merge(side, on=["season", "fixture", "was_home"], how="left", validate="m:1").sort_values(["code", "kickoff_time", "fixture"]).reset_index(drop=True)
    v, m = own_volume(x, "y"), x.minutes.fillna(0)
    ok = x.dc_y.notna() & v.notna()
    day = ((x.kickoff_time - pd.Timestamp("2010-01-01")).dt.total_seconds() / 86400).to_numpy()
    pre, _, _ = V.B01.decayed_pre(x.code.to_numpy(np.int64), day, np.c_[np.where(ok, v * m, 0), np.where(ok, m, 0)].astype(float), V.DC_HL)
    q = pd.DataFrame(pre, columns=["dcs_n", "dcs_m"]).groupby([x.code, x.season, x["round"]]).transform("first")
    return q.assign(_i=x._i).sort_values("_i")[["dcs_n", "dcs_m"]].set_index(d.index)


def level(d, y):
    """League-average volume behind a defender and behind the others, last season of the training data."""
    k = (d.season == d.season.max()) & y.notna() & (d.minutes.fillna(0) > 0) & (d.position != "GKP")
    e = d.position == "DEF"
    return {"DEF": float(y[k & e].mean()), "MF": float(y[k & ~e].mean())}


def add_inputs(d, lev):
    """dcx_1..4 from dcv (forecast volume), dcs_n, dcs_m."""
    e, b = (d.position == "DEF").to_numpy(), np.where(d.position == "DEF", lev["DEF"], lev["MF"])
    a, s = np.log(d.dcv.fillna(pd.Series(b, d.index)).to_numpy(float) / b), np.log((d.dcs_n.to_numpy(float) + b * SHRINK) / (d.dcs_m.to_numpy(float) + SHRINK) / b)
    return d.assign(dcx_1=a * e, dcx_2=a * ~e, dcx_3=s * e, dcx_4=s * ~e)


def design(df, prior):
    return np.c_[DESIGN0(df, prior), df[["dcx_1", "dcx_2", "dcx_3", "dcx_4"]].to_numpy(float)]


# ------------------------------------------------------------------ training data and fit
def training():
    d = F49.training_rows()
    m = T.matches()[MATCH].reset_index(drop=True)
    pm = appearances()
    m = m.merge(counts(pm[pm.season < SEASON], pd.read_parquet(F49.MODELS / "dc_history.parquet")), on=["season", "fixture"], how="left", validate="m:1")
    m = m.merge(yellows(pm[pm.season < SEASON]), on=["season", "fixture"], how="left", validate="m:1")
    sc = scales(m)
    fv, act = by_side(volumes(m, sc), "v"), by_side(m, "y")
    d["was_home"] = d.was_home.astype(bool)
    d = d.join(seen(d, act))
    j = d[["season", "fixture", "was_home", "position"]].merge(fv, on=["season", "fixture", "was_home"], how="left", validate="m:1").merge(act, on=["season", "fixture", "was_home"], how="left", validate="m:1")
    d["dcv"], d["_y"] = own_volume(j, "v").to_numpy(), own_volume(j, "y").to_numpy()
    d["yf"] = np.log(j.v_yc.to_numpy(float))
    e = pd.read_parquet(F49.RES / "extra.parquet", columns=KEY + ["odds_f", "odds_a", "lam_f", "lam_a"])
    d = d.merge(e, on=KEY, how="left", validate="1:1")
    return d, m, sc


def rates(d, kind):
    f, a = {"own": ("odds_f", "odds_a"), "lagged": ("lam_f", "lam_a"), "pi": ("xg_for_pi", "xg_against_pi")}[kind]
    return d.assign(log_lamf=np.log(d[f]), log_lama=np.log(d[a]))


def fit_one(d, ts, kind, lev, base=False):
    """48's fit with the longer design. Trained on seasons before ts with recorded counts; volumes exist from 2017-18."""
    q = rates(add_inputs(d[(d.season < ts) & (d.season >= "2017-18") & (d.minutes > 0)], lev), kind)
    keep = V.dc_design
    V.dc_design = DESIGN0 if base else design
    try:
        return V.fit_dc(q, ts)
    finally:
        V.dc_design = keep


def fit_yellow(d, ts, kind, pri, kmap, base=False):
    """48's yellow-card model with one more input: yf, the log of the team's forecast yellow cards in this match."""
    a = rates(d[(d.season < ts) & (d.minutes > 0) & d.yf.notna()], kind)
    a = a.assign(sub=1. - a.started, sub_lm=(1. - a.started) * np.log(a.e))
    F, _ = V.features(a, pri, kmap)
    sp_ = V.specs(V.LIVE)["yellow"]
    return V.fit_glm(pd.concat([a, F], axis=1), sp_ if base else {**sp_, "x": sp_["x"] + ["yf"]})


def fit():
    OUT.mkdir(parents=True, exist_ok=True)
    d, m, sc = training()
    assert d.season.max() < SEASON and m.season.max() < SEASON
    lev = level(d, d._y)
    M = {"fits": {k: fit_one(d, SEASON, k, lev) for k in ("own", "lagged", "pi")}, "level": lev, "scales": sc, "created_utc": pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")}
    H = pd.read_parquet(F49.RES / "split_half.parquet")
    pri, kmap = V.priors(d[d.minutes > 0]), V.X13.estimate_k_full(H, int(SEASON[:4]) - 1)
    M["yellow"] = {k: fit_yellow(d, SEASON, k, pri, kmap) for k in ("own", "lagged", "pi")}
    print("yellow, team forecast:", {k: round(float(f["beta"][f["names"].index("yf")]), 2) for k, f in M["yellow"].items()})
    m.to_parquet(OUT / "matches_to_2025-26.parquet", index=False)
    pickle.dump(M, open(OUT / f"defcon_{SEASON}.pkl", "wb"), protocol=5)
    print("level", lev)
    for k, f in M["fits"].items():
        print(f"{k:7s} {f['n']:,} rows; volume DEF, MF, seen DEF, MF:", np.round(f["beta"][7:11], 2), "se", np.round(np.sqrt(np.diag(f["cov"]))[7:11], 2))


# ------------------------------------------------------------------ live inputs
def live_inputs(d, m, act, hist_rows, lev, sc):
    """Adds dcv, dcs_* and dcx_* to the rows d to be forecast. m: past matches and this season's, `deadline` on the ones to forecast;
    act: by_side(actual volumes); hist_rows: every earlier appearance with dc_y."""
    fv = by_side(volumes(m, sc), "v")
    fv = fv[fv.season == d.season.iloc[0]].dropna(subset=["v_cbi"])
    j = d[["season", "fixture", "was_home", "position"]].assign(was_home=d.was_home.astype(bool)).merge(fv, on=["season", "fixture", "was_home"], how="left", validate="m:1")
    d["dcv"], d["yf"] = own_volume(j, "v").to_numpy(), np.log(j.v_yc.to_numpy(float))
    c = ["season", "fixture", "element", "code", "round", "position", "kickoff_time", "minutes", "was_home"]
    first = d.sort_values(["kickoff_time", "fixture"]).drop_duplicates("element")[c].assign(minutes=np.nan, dc_y=np.nan, round=99)
    z = pd.concat([hist_rows[c + ["dc_y"]], first], ignore_index=True)
    s = pd.concat([z, seen(z, act)], axis=1).iloc[len(hist_rows):].set_index("element")
    k = s.loc[d.element]
    f = .5 ** ((d.kickoff_time.to_numpy() - k.kickoff_time.to_numpy()) / np.timedelta64(1, "D") / V.DC_HL)
    d["dcs_n"], d["dcs_m"] = k.dcs_n.to_numpy() * f, k.dcs_m.to_numpy() * f
    for q, v in add_inputs(d, lev)[["dcx_1", "dcx_2", "dcx_3", "dcx_4"]].items():
        d[q] = v
    return d


def forecast(args):
    M = pickle.load(open(OUT / f"defcon_{SEASON}.pkl", "rb"))
    folder = ROOT / "data" / "forecasts_v4" if "--live" in args else FORECASTS      # --live: where publish_v4.py takes the forecast from
    F49.FORECASTS = F26.FORECASTS = folder
    rates0, sim0, write0, info, gates = F49.match_rates, F49.simulate, F26.write, {}, []

    def gate(name, ok, detail=""):
        gates.append((name, bool(ok), detail))
        print(("PASS " if ok else "FAIL ") + name + ("  " + detail if detail else ""), flush=True)
        if not ok:
            sys.exit("V4DC GATE FAILED: nothing written")

    def match_rates(d, fixtures, rounds, deadline):
        """49 calls this with the rows to forecast just before it simulates them: the place to add the new inputs."""
        hist = pd.read_parquet(F49.MODELS / "dc_history.parquet")
        pm = appearances().query("season == @SEASON")
        cm = F49.season_matches(fixtures, rounds, deadline).merge(counts(pm, hist), on=["season", "fixture"], how="left", validate="1:1")
        cm = cm.merge(yellows(pm), on=["season", "fixture"], how="left", validate="1:1")
        done = cm[cm.finished]
        full = done[[f"{s}_{c}" for s in ("home", "away") for c in (*ACT, "yc")]].notna().all(axis=1)
        cm.loc[~cm.finished, [f"{s}_{c}" for s in ("home", "away") for c in (*ACT, "yc")]] = np.nan
        gate("V4DC defensive counts present for the finished matches", full.mean() >= .97 if len(done) else True, f"{int(full.sum())} of {len(done)}")
        m = pd.concat([pd.read_parquet(OUT / "matches_to_2025-26.parquet").assign(deadline=pd.NaT), cm[[c for c in cm if c in MATCH or c.split("_")[-1] in (*ACT, "yc")]]], ignore_index=True)
        m["deadline"], m["bcd"] = pd.to_datetime(m.deadline), m.bcd.astype(bool)
        h = V.X13.load(SEASON)
        h = h[h.position.isin(F49.A30.POS)].reset_index(drop=True)
        h = pd.concat([h, V.dc_features(h, hist)], axis=1)
        live_inputs(d, m, by_side(m, "y"), h, M["level"], M["scales"])
        b = d.position.eq("DEF").map({True: M["level"]["DEF"], False: M["level"]["MF"]})
        r = d.dcv / b
        gate("V4DC a volume forecast for every row", d.dcv.notna().all())
        gate("V4DC volumes plausible", r.between(.5, 1.8).all(), f"against the league level: {r.min():.2f}-{r.max():.2f}, mean {r.mean():.2f}")
        y = np.exp(d.yf)
        gate("V4DC team yellow-card forecasts plausible", y.between(.7, 4).all(), f"{y.min():.2f}-{y.max():.2f} a match, mean {y.mean():.2f}")
        info["inputs"] = d[KEY + ["round", "yf", "dcv", "dcs_n", "dcs_m", "dcx_1", "dcx_2", "dcx_3", "dcx_4"]].copy()
        return rates0(d, fixtures, rounds, deadline)

    def simulate(mod, S, rng, J=40):
        kind = {"v3_odds": "own", "v2": "lagged", "v2_nolam": "pi"}[mod["tag"]]
        keep, V.dc_design = V.dc_design, design
        try:
            return sim0({**mod, "dc": M["fits"][kind], "fits": {**mod["fits"], "yellow": M["yellow"][kind]}}, S, rng, J)
        finally:
            V.dc_design = keep

    def write(out, el, boot, fx, season, t, deadline, rounds, name, mod, g, n_sub):
        e = out[out.position != "GKP"].e_dc
        gate("V4DC defcon chances plausible", e.between(0, .95).all() and .05 < e.mean() < .4, f"mean {e.mean():.3f}, max {e.max():.3f}")
        write0(out, el, boot, fx, season, t, deadline, rounds, name, {**mod, "tag": mod["tag"].replace("v4", "v4dc")}, g + gates, n_sub)
        info["inputs"].to_parquet(folder / f"inputsdc_{season}_gw{t:02d}_{name}.parquet", index=False)

    F49.match_rates, F49.simulate, F26.write = match_rates, simulate, write
    F57.main([a for a in args if a != "--live"])


# ------------------------------------------------------------------ check
def check(ts="2025-26", t=20):
    from scipy.stats import nbinom
    d, m, sc = training()
    lev = level(d[d.season < ts], d._y[d.season < ts])
    te = rates(add_inputs(d[(d.season == ts) & (d.started == 1) & d.dc_y.notna()], lev), "own")
    thr, y, res = np.where(te.position == "DEF", 10, 12), te.dc_y.to_numpy(), {}
    hit = (y >= thr).astype(int)
    for n, base in (("now", True), ("new", False)):
        f = fit_one(d, ts, "own", lev, base)
        X = (DESIGN0 if base else design)(te, f["prior"])
        mu, r = np.exp(X @ f["beta"][:-2] + (1 + f["beta"][-2]) * np.log(te.e.to_numpy(float))), 1 / f["beta"][-1]
        p = np.clip(nbinom.sf(thr - 1, r, r / (r + mu)), 1e-5, 1 - 1e-5)
        res[n] = np.where(hit == 1, np.log(p), np.log(1 - p))
        for g in ("DEF", "MID", "FWD"):
            k = (te.position == g).to_numpy()
            print(f"{n} {g}: log loss {-res[n][k].mean():.4f}, actual/predicted hits {hit[k].sum() / p[k].sum():.3f}")
    q = pd.Series(res["new"] - res["now"]).groupby(te.fixture.to_numpy()).sum().to_numpy()
    b = q[np.random.default_rng(0).integers(0, len(q), (2000, len(q)))].sum(1)
    print(f"{ts}, fitted once on earlier seasons: gain {q.sum():+.1f} nats (95% {np.percentile(b, 2.5):+.1f} to {np.percentile(b, 97.5):+.1f}), log loss {-res['now'].mean():.4f} -> {-res['new'].mean():.4f}")

    # yellow cards, each season fitted on the earlier ones
    H, tot = pd.read_parquet(F49.RES / "split_half.parquet"), {}
    for s in ("2020-21", "2021-22", "2022-23", "2023-24", "2024-25", "2025-26"):
        a = d[(d.season < s) & (d.minutes > 0)]
        pri, km = V.priors(a), V.X13.estimate_k_full(H, int(s[:4]) - 1)
        q = rates(d[(d.season == s) & (d.started == 1) & (d.position != "GKP")], "own")
        q = pd.concat([q.assign(sub=0., sub_lm=0., const=1., log_minutes=np.log(q.e)), V.features(q, pri, km)[0]], axis=1)
        yy, L = (q.yellow_cards > 0).to_numpy(), []
        for base in (True, False):
            f = fit_yellow(d, s, "own", pri, km, base)
            mu_ = np.exp(q[f["names"]].to_numpy(float) @ f["beta"]) * q.e.to_numpy()
            L.append(np.where(yy, np.log(-np.expm1(-mu_)), -mu_))
        g = pd.Series(L[1] - L[0]).groupby(q.fixture.to_numpy()).sum().to_numpy()
        tot[s] = g
        print(f"yellow {s}: {g.sum():+.1f} nats, log loss {-L[0].mean():.4f} -> {-L[1].mean():.4f}, actual/predicted {yy.sum() / -np.expm1(-mu_).sum():.3f}")
    for n, g in (("2020-21..2024-25", np.concatenate([v for k_, v in tot.items() if k_ < "2025-26"])), ("2025-26", tot["2025-26"])):
        b = g[np.random.default_rng(0).integers(0, len(g), (2000, len(g)))].sum(1)
        print(f"yellow {n}: {g.sum():+.1f} nats (95% {np.percentile(b, 2.5):+.1f} to {np.percentile(b, 97.5):+.1f})")

    # one past deadline through the live path, with everything from it on removed
    k = (d.season == ts) & (d["round"] == t)
    dl = m.deadline[(m.season == ts) & m.fixture.isin(d.fixture[k])].min()
    mm = m.copy()
    late = (mm.t >= dl).to_numpy()
    mm.loc[late, [f"{s}_{c}" for s in ("home", "away") for c in (*ACT, "yc")]] = np.nan
    mm["deadline"] = mm.deadline.where((mm.season == ts) & mm.fixture.isin(d.fixture[k]))
    past = d[d.kickoff_time < dl]
    x = d.loc[k, KEY + ["code", "round", "position", "kickoff_time", "minutes", "was_home"]].reset_index(drop=True)
    x = live_inputs(x, mm, by_side(mm, "y"), past, lev, sc)
    w = add_inputs(d[k], lev).drop(columns=["round"]).merge(x[KEY + ["yf", "dcv", "dcx_1", "dcx_2", "dcx_3", "dcx_4"]], on=KEY, suffixes=("", "_l"), validate="1:1")
    w = w[(w.position != "GKP")]
    print(f"{ts} GW{t} through the live path, {len(w)} outfield rows: largest difference", {c: float(np.nanmax(np.abs(w[c] - w[c + "_l"]))) for c in ("yf", "dcv", "dcx_1", "dcx_2", "dcx_3", "dcx_4")}, "missing", int(x.dcv.isna().sum()))


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"fit": fit, "check": check, "forecast": lambda: forecast(sys.argv[2:])}.get(cmd, lambda: print(__doc__))()
