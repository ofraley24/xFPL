#!/usr/bin/env python3
"""League-table forecasts from the pi ratings: match win/draw/loss chances and a Monte Carlo season simulator.

Modes
  --match      Match-level backtest: model 1X2 (Poisson + Dixon-Coles rho, both fitted before 2019-08-01) against
               closing odds from football-data.co.uk (Pinnacle closing, market-average closing where Pinnacle is
               missing), 2019-20 onward = out of sample for every parameter.
  --backtest   Season replay: for every completed league-season 2015-16..2025-26 (6 leagues), predict the final
               table at checkpoints (after 10/16/20/30 of 38 rounds, scaled for 34-round leagues) from ratings as
               they stood then, simulate the remaining fixtures and score against the actual final table.
               Rating uncertainty: each simulated season draws a fixed attack/defence offset per team, N(0, sigma).
               sigma is chosen on 2015-16..2018-19 only and reported on 2019-20..2025-26.
  --current    Forecast the current EPL season from today's ratings and FPL's remaining fixture list.

Ratings: the same replay and per-season drift settings as analysis/17_build_asof_ratings.py (fitted_params_pre2019,
online closed-doors home advantage). Outputs go to data/league_table/.
"""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
from config import BCD_PERIODS, in_periods  # noqa: E402

sp = importlib.util.spec_from_file_location("r11", ROOT / "pipeline" / "11_pi_ratings_to_fpl.py")
R11 = importlib.util.module_from_spec(sp)
sp.loader.exec_module(R11)
PARAMS = json.load(open(ROOT / "data/interim/pre2019/fitted_params_pre2019.json"))
RHO = PARAMS["rho"]
OUT = ROOT / "data" / "league_table"
WHAT_IF_TEAM = "Manchester City"      # --current also gives the table with this team relegated off the pitch
FD = OUT / "fd_raw"
SEL = {int(r.season[:4]): (r.drift_lr, r.ha_lr) for r in pd.read_csv(ROOT / "docs/ratings_asof_selection.csv").itertuples()}
FD_CODE = {"EPL": "E0", "Bundesliga": "D1", "La_liga": "SP1", "Serie_A": "I1", "Ligue_1": "F1"}
CHECKS = (10, 16, 20, 30)          # rounds played, out of 38
GMAX = 11                           # goals 0..10


def setting(season):
    return (0.002, 0.0) if season < 2019 else SEL[min(season, 2025)]


# ---------------------------------------------------------------- ratings
def snap_all(model, st_, bcd, n0, league="EPL"):
    """Replacement for R11.snapshot_state: every league's ratings at once."""
    return {"leagues": {lg: {"att": dict(rs.attack), "def": dict(rs.defence), "c": model.league_intercepts[lg]}
                        for lg, rs in model.ratings.items()},
            "h_crowd": st_["h"], "h_bcd": R11.bcd_home_adv(st_, n0) if bcd else st_["h"], "scale": model.scale}


def replay_all(snap_times=None):
    """One replay per drift setting. Returns matches (with lam/mu from their own season's setting) and
    {setting: model} whose .snapshots hold all-league states at snap_times."""
    R11.snapshot_state = snap_all
    m = R11.load_matches_with_clock()
    m["setting"] = [setting(s) for s in m.season]
    lam = np.full(len(m), np.nan)
    mu = np.full(len(m), np.nan)
    models = {}
    for st in sorted(set(m.setting)):
        model, h = R11.replay(m, PARAMS, bcd=True, bcd_prior_n=50, drift_lr=st[0], ha_lr=st[1], snap_times=snap_times)
        mk = (m.setting == st).to_numpy()
        lam[mk], mu[mk] = h.lam.to_numpy()[mk], h.mu.to_numpy()[mk]
        models[st] = model
    m["lam"], m["mu"] = lam, mu
    m["bcd"] = False
    for lg, per in BCD_PERIODS.items():
        mk = (m.league == lg).to_numpy()
        if per and mk.any():
            m.loc[mk, "bcd"] = in_periods(m.date[mk], per)
    return m, models


# ---------------------------------------------------------------- match model
def dc_grid(lam, mu, rho=RHO):
    """(n, GMAX, GMAX) score probabilities, Poisson with Dixon-Coles low-score correction."""
    lam, mu = np.atleast_1d(lam)[:, None], np.atleast_1d(mu)[:, None]
    k = np.arange(GMAX)
    from scipy.stats import poisson
    ph, pa = poisson.pmf(k, lam), poisson.pmf(k, mu)
    g = ph[:, :, None] * pa[:, None, :]
    lm, mm = lam[:, 0], mu[:, 0]
    g[:, 0, 0] *= 1 - lm * mm * rho
    g[:, 0, 1] *= 1 + lm * rho
    g[:, 1, 0] *= 1 + mm * rho
    g[:, 1, 1] *= 1 - rho
    g = np.clip(g, 0, None)
    return g / g.sum(axis=(1, 2), keepdims=True)


def one_x_two(lam, mu):
    g = dc_grid(lam, mu)
    tri = np.tril(np.ones((GMAX, GMAX)), -1)            # home > away
    return np.stack([(g * tri).sum((1, 2)), np.trace(g, axis1=1, axis2=2), (g * tri.T).sum((1, 2))], 1)


# ---------------------------------------------------------------- odds
def load_odds():
    rows = []
    for lg, code in FD_CODE.items():
        for f in sorted(FD.glob(f"{code}_*.csv")):
            d = pd.read_csv(f, encoding="latin1", on_bad_lines="skip")
            d = d[d.HomeTeam.notna() & d.FTHG.notna()]
            y = 2000 + int(f.stem.split("_")[1][:2])
            pin = d[["PSCH", "PSCD", "PSCA"]] if "PSCH" in d else None
            avg = d[["AvgCH", "AvgCD", "AvgCA"]] if "AvgCH" in d else None
            o = pin.to_numpy(float) if pin is not None else np.full((len(d), 3), np.nan)
            src = np.where(np.isfinite(o).all(1), "pinnacle", "")
            if avg is not None:
                fill = ~np.isfinite(o).all(1)
                o[fill] = avg.to_numpy(float)[fill]
                src[fill & np.isfinite(o).all(1)] = "average"
            rows.append(pd.DataFrame({"league": lg, "season": y, "date": pd.to_datetime(d.Date, dayfirst=True).dt.normalize(),
                                      "fd_home": d.HomeTeam, "fd_away": d.AwayTeam, "hg": d.FTHG.astype(int),
                                      "ag": d.FTAG.astype(int), "oH": o[:, 0], "oD": o[:, 1], "oA": o[:, 2], "src": src}))
    return pd.concat(rows, ignore_index=True)


def match_odds(m, od):
    """Attach odds to Understat matches. Team names are mapped by majority vote over rows that agree on
    league, date and score, then matched on (league, day +-1, home, away)."""
    mm = m.reset_index(drop=True)
    mm = mm.assign(day=mm.date.dt.normalize())
    votes = {}
    key = mm.groupby(["league", "day", "home_goals", "away_goals"])
    idx = {k: v for k, v in key.groups.items() if len(v) == 1}
    for r in od.itertuples():
        i = idx.get((r.league, r.date, r.hg, r.ag))
        if i is None:
            continue
        u = mm.loc[i[0]]
        for a, b in ((r.fd_home, u.home_team), (r.fd_away, u.away_team)):
            votes.setdefault((r.league, a), {}).setdefault(b, 0)
            votes[(r.league, a)][b] += 1
    nmap = {k: max(v, key=v.get) for k, v in votes.items()}
    od = od.assign(home_team=[nmap.get((l, t)) for l, t in zip(od.league, od.fd_home)],
                   away_team=[nmap.get((l, t)) for l, t in zip(od.league, od.fd_away)])
    out = pd.Series([None] * len(mm), dtype=object)
    look = {(r.league, r.home_team, r.away_team, r.date): r.Index for r in od.itertuples()}
    for i, r in enumerate(mm.itertuples()):
        for dd in (0, -1, 1):
            j = look.get((r.league, r.home_team, r.away_team, r.day + pd.Timedelta(days=dd)))
            if j is not None:
                out[i] = j
                break
    j = out.dropna().astype(int)
    res = mm.copy()
    for c in ("oH", "oD", "oA", "src", "hg", "ag"):
        res[c] = np.nan if c != "src" else None
        res.loc[j.index, c] = od.loc[j.to_numpy(), c].to_numpy()
    bad = res.hg.notna() & ((res.hg != res.home_goals) | (res.ag != res.away_goals))
    res.loc[bad, ["oH", "oD", "oA"]] = np.nan
    return res, int(bad.sum())


def scores_1x2(p, y):
    """log loss and RPS per row; p (n,3) H/D/A, y in {0,1,2}."""
    ll = -np.log(np.clip(p[np.arange(len(y)), y], 1e-12, None))
    cp = np.cumsum(p, 1)[:, :2]
    cy = np.cumsum(np.eye(3)[y], 1)[:, :2]
    return ll, ((cp - cy) ** 2).sum(1) / 2


def run_match(m):
    od = load_odds()
    mo, bad = match_odds(m[m.league.isin(FD_CODE)], od)
    mo = mo[np.isfinite(mo[["oH", "oD", "oA"]].astype(float)).all(1)].copy()
    y = np.where(mo.home_goals > mo.away_goals, 0, np.where(mo.home_goals == mo.away_goals, 1, 2))
    pm = one_x_two(mo.lam.to_numpy(), mo.mu.to_numpy())
    inv = 1 / mo[["oH", "oD", "oA"]].to_numpy(float)
    pk = inv / inv.sum(1, keepdims=True)
    llm, rpm = scores_1x2(pm, y)
    llk, rpk = scores_1x2(pk, y)
    mo = mo.assign(y=y, pH=pm[:, 0], pD=pm[:, 1], pA=pm[:, 2], kH=pk[:, 0], kD=pk[:, 1], kA=pk[:, 2],
                   ll_model=llm, ll_mkt=llk, rps_model=rpm, rps_mkt=rpk,
                   period=np.where(mo.season >= 2019, "2019-20 on (out of sample)", "2014-19 (params fitted)"))
    mo.to_csv(OUT / "match_backtest.csv", index=False)
    print(f"matched {len(mo)} matches with odds ({bad} score mismatches dropped)")
    g = mo.groupby(["period"]).agg(n=("y", "size"), ll_model=("ll_model", "mean"), ll_mkt=("ll_mkt", "mean"),
                                   rps_model=("rps_model", "mean"), rps_mkt=("rps_mkt", "mean"))
    print(g.round(4).to_string())
    oos = mo[mo.season >= 2019]
    print(oos.groupby("league").agg(n=("y", "size"), rps_model=("rps_model", "mean"), rps_mkt=("rps_mkt", "mean")).round(4).to_string())
    print("calibration, out of sample (mean forecast vs frequency):")
    for c, k in (("pH", 0), ("pD", 1), ("pA", 2)):
        b = pd.qcut(oos[c], 10, duplicates="drop")
        t = oos.groupby(b).apply(lambda d: pd.Series({"model": d[c].mean(), "actual": (d.y == k).mean(), "n": len(d)}))
        print(c, " ".join(f"{a:.2f}/{b_:.2f}" for a, b_ in zip(t.model, t.actual)))
    return mo


# ---------------------------------------------------------------- season simulator
def simulate(teams, played, fixtures, snap, league, sigma, n_sims, rng, odds=None):
    """teams: list; played: DataFrame home_team/away_team/home_goals/away_goals; fixtures: remaining with
    home_team/away_team/bcd. Returns points (S,T), positions (S,T) 1-based.
    odds: optional (F,3) probabilities -> outcome-only simulation (market benchmark)."""
    ti = {t: i for i, t in enumerate(teams)}
    T, S = len(teams), n_sims
    pts = np.zeros(T)
    gd = np.zeros(T)
    gf = np.zeros(T)
    for r in played.itertuples():
        h, a = ti[r.home_team], ti[r.away_team]
        gf[h] += r.home_goals; gf[a] += r.away_goals
        gd[h] += r.home_goals - r.away_goals; gd[a] += r.away_goals - r.home_goals
        pts[h] += 3 * (r.home_goals > r.away_goals) + (r.home_goals == r.away_goals)
        pts[a] += 3 * (r.away_goals > r.home_goals) + (r.home_goals == r.away_goals)
    P = np.tile(pts, (S, 1))
    GD = np.tile(gd, (S, 1))
    GF = np.tile(gf, (S, 1))
    L = snap["leagues"][league]
    ea = rng.normal(0, sigma, (S, T)) if sigma > 0 else np.zeros((S, T))
    ed = rng.normal(0, sigma, (S, T)) if sigma > 0 else np.zeros((S, T))
    sc = snap["scale"]
    for f, r in enumerate(fixtures.itertuples()):
        h, a = ti[r.home_team], ti[r.away_team]
        if odds is not None:
            u = rng.random(S)
            o = np.where(u < odds[f, 0], 0, np.where(u < odds[f, 0] + odds[f, 1], 1, 2))
            P[:, h] += np.where(o == 0, 3, np.where(o == 1, 1, 0))
            P[:, a] += np.where(o == 2, 3, np.where(o == 1, 1, 0))
            continue
        hadv = snap["h_bcd"] if r.bcd else snap["h_crowd"]
        ah, dh = L["att"].get(r.home_team, 0.0), L["def"].get(r.home_team, 0.0)
        aa, da = L["att"].get(r.away_team, 0.0), L["def"].get(r.away_team, 0.0)
        lam = np.exp(L["c"] + hadv + (ah + ea[:, h] - da - ed[:, a]) / sc)
        mu = np.exp(L["c"] + (aa + ea[:, a] - dh - ed[:, h]) / sc)
        g = dc_grid(lam, mu).reshape(S, -1).cumsum(1)
        k = (g < rng.random(S)[:, None]).sum(1).clip(0, GMAX * GMAX - 1)
        hg, ag = k // GMAX, k % GMAX
        P[:, h] += 3 * (hg > ag) + (hg == ag)
        P[:, a] += 3 * (ag > hg) + (hg == ag)
        GD[:, h] += hg - ag; GD[:, a] += ag - hg
        GF[:, h] += hg; GF[:, a] += ag
    key = P * 1e6 + GD * 1e3 + GF + rng.random((S, T)) * 0.5     # points, goal difference, goals for, coin
    order = np.argsort(-key, 1)
    pos = np.empty_like(order)
    pos[np.arange(S)[:, None], order] = np.arange(1, T + 1)
    return P, pos


def final_table(df):
    teams = sorted(set(df.home_team) | set(df.away_team))
    t = pd.DataFrame(0.0, index=teams, columns=["pts", "gd", "gf"])
    for r in df.itertuples():
        hw, d = r.home_goals > r.away_goals, r.home_goals == r.away_goals
        t.loc[r.home_team] += [3 * hw + d, r.home_goals - r.away_goals, r.home_goals]
        t.loc[r.away_team] += [3 * (r.away_goals > r.home_goals) + d, r.away_goals - r.home_goals, r.away_goals]
    t = t.sort_values(["pts", "gd", "gf"], ascending=False)
    t["pos"] = np.arange(1, len(t) + 1)
    return t


def score_season(teams, P, pos, actual):
    T = len(teams)
    a_pos = actual.loc[teams, "pos"].to_numpy()
    a_pts = actual.loc[teams, "pts"].to_numpy()
    pd_ = np.stack([(pos == k).mean(0) for k in range(1, T + 1)], 1)       # (T, T) team x position
    cp = np.cumsum(pd_, 1)[:, :-1]
    cy = (np.arange(1, T)[None, :] >= a_pos[:, None]).astype(float)
    rps = ((cp - cy) ** 2).sum(1) / (T - 1)
    lo, hi = np.percentile(P, 10, 0), np.percentile(P, 90, 0)
    out = pd.DataFrame({"team": teams, "exp_pts": P.mean(0), "act_pts": a_pts, "act_pos": a_pos, "rps": rps,
                        "p_title": pd_[:, 0], "p_top4": pd_[:, :4].sum(1), "p_bottom3": pd_[:, -3:].sum(1),
                        "in80": (a_pts >= lo) & (a_pts <= hi)})
    out["y_title"], out["y_top4"], out["y_bottom3"] = a_pos == 1, a_pos <= 4, a_pos > T - 3
    return out


def league_seasons(m):
    ls = []
    for (lg, s), d in m.groupby(["league", "season"]):
        n = len(set(d.home_team) | set(d.away_team))
        if 2015 <= s <= 2025 and len(d) == n * (n - 1):
            ls.append((lg, s))
    return ls


def checkpoints(m, ls):
    """{(league, season, k): time} - snapshot time after k of 38 rounds (scaled), and the full list."""
    cps = {}
    for lg, s in ls:
        d = m[(m.league == lg) & (m.season == s)].sort_values("t")
        n = len(set(d.home_team))
        rounds = 2 * (n - 1)
        for k in CHECKS:
            cut = int(round(k / 38 * rounds * n / 2))
            cps[(lg, s, k)] = d.t.iloc[cut]
    return cps


def run_backtest(sigmas, n_sims, odds_bench=True):
    m0 = R11.load_matches_with_clock()
    ls = league_seasons(m0)
    cps = checkpoints(m0, ls)
    m, models = replay_all(sorted(set(cps.values())))
    mo = None
    if odds_bench:
        f = OUT / "match_backtest.csv"
        mo = pd.read_csv(f, parse_dates=["date", "t"]) if f.exists() else run_match(m)
        mo = mo.set_index(["league", "home_team", "away_team", "season"])[["kH", "kD", "kA"]]
    rng = np.random.default_rng(20261215)
    rows = []
    for (lg, s, k), T0 in cps.items():
        d = m[(m.league == lg) & (m.season == s)]
        snap = models[setting(s)].snapshots[pd.Timestamp(T0)]
        teams = sorted(set(d.home_team))
        played, rem = d[d.t < T0], d[d.t >= T0]
        actual = final_table(d)
        n_left = rem.groupby("home_team").size().reindex(teams, fill_value=0) + rem.groupby("away_team").size().reindex(teams, fill_value=0)
        now = final_table(played).reindex(teams)
        gp = (len(teams) - 1) * 2 - n_left
        ppg = now.pts + now.pts / gp * n_left
        base = {"league": lg, "season": s, "k": k, "n_teams": len(teams)}
        for sg in sigmas:
            P, pos = simulate(teams, played, rem, snap, lg, sg, n_sims, rng)
            sc = score_season(teams, P, pos, actual).assign(**base, method=f"model s={sg}")
            rows.append(sc)
        rows.append(pd.DataFrame({"team": teams, "exp_pts": ppg.to_numpy(), "act_pts": actual.loc[teams, "pts"].to_numpy(),
                                  **base, "method": "points per game"}))
        if mo is not None and lg in FD_CODE:
            key = list(zip([lg] * len(rem), rem.home_team, rem.away_team, rem.season))
            od = mo.reindex(key).to_numpy(float)
            if np.isfinite(od).all():
                P, pos = simulate(teams, played, rem, snap, lg, 0, n_sims, rng, odds=od)
                rows.append(score_season(teams, P, pos, actual).assign(**base, method="closing odds (hindsight)"))
    res = pd.concat(rows, ignore_index=True)
    res.to_csv(OUT / "season_backtest.csv", index=False)
    return res


def summarise(res):
    res = res.assign(split=np.where(res.season <= 2018, "tune 2015-19", "test 2019-26"),
                     err=(res.exp_pts - res.act_pts).abs())
    g = res.groupby(["split", "method", "k"]).agg(mae_pts=("err", "mean"), rps=("rps", "mean"), cov80=("in80", "mean"))
    print(g.round(3).unstack("k").to_string())
    sims = res[res.method.str.startswith(("model", "closing"))]
    for c in ("title", "top4", "bottom3"):
        sims = sims.assign(**{f"bs_{c}": (sims[f"p_{c}"] - sims[f"y_{c}"]) ** 2})
    print(sims.groupby(["split", "method"])[["bs_title", "bs_top4", "bs_bottom3"]].mean().round(4).to_string())


def relegate(pos, i):
    """Positions (S,T) when team i is relegated whatever its points: it takes last place and
    every team below it moves up one. Every result stands, so the other teams' points do not change."""
    out = pos - (pos > pos[:, [i]])
    out[:, i] = pos.shape[1]
    return out


def position_chances(pos):
    """Per-team summaries of simulated positions (S,T)."""
    T = pos.shape[1]
    return {"exp_pos": pos.mean(0), "p_title": (pos == 1).mean(0), "p_top4": (pos <= 4).mean(0),
            "p_top5": (pos <= 5).mean(0), "p_releg": (pos > T - 3).mean(0),
            "pos_dist": [list(np.round([(pos[:, i] == k).mean() for k in range(1, T + 1)], 4)) for i in range(T)]}


def run_current(sigma, n_sims):
    """Current EPL season. Team ratings as of the last match in the match data (Understat/Core-Insights); results
    played so far from FPL's fixture list, provisional ones included, so a result counts in the table as soon as FPL
    has it even if the match data (and so the ratings) are a gameweek behind."""
    fx = pd.read_csv(ROOT / "data/fpl/fpl_fixtures.csv")
    season = fx.season.iloc[0]
    cw = pd.read_csv(ROOT / "data/crosswalk/team_crosswalk.csv")
    name = cw[cw.season == season].set_index("fpl_team_id").us_team
    m0 = R11.load_matches_with_clock()
    now = m0.t.max() + pd.Timedelta(seconds=1)
    m, models = replay_all([now])
    y = int(season[:4])
    d = m[(m.league == "EPL") & (m.season == y)]
    fx = fx.assign(home_team=fx.team_h.map(name), away_team=fx.team_a.map(name), bcd=False)
    assert fx.home_team.notna().all() and fx.away_team.notna().all() and len(fx) == 380
    done = fx.finished.astype(bool) | fx.finished_provisional.astype(bool)
    played = fx[done].rename(columns={"team_h_score": "home_goals", "team_a_score": "away_goals"})
    assert played.home_goals.notna().all() and played.away_goals.notna().all()
    played = played.astype({"home_goals": int, "away_goals": int})
    rem = fx[~done]
    # every match the ratings have seen must be a finished FPL fixture with the same score
    chk = d.merge(played, on=["home_team", "away_team"], how="left", suffixes=("", "_fpl"))
    bad = chk[(chk.home_goals != chk.home_goals_fpl) | (chk.away_goals != chk.away_goals_fpl)]
    assert bad.empty, bad[["home_team", "away_team", "home_goals", "away_goals", "home_goals_fpl", "away_goals_fpl"]]
    teams = sorted(set(name))
    snap = models[setting(y)].snapshots[now]
    rng = np.random.default_rng(20261215)
    P, pos = simulate(teams, played, rem, snap, "EPL", sigma, n_sims, rng)
    T = len(teams)
    table = final_table(played).reindex(teams)
    L = snap["leagues"]["EPL"]
    out = pd.DataFrame({"team": teams, "played": [int(((played.home_team == t) | (played.away_team == t)).sum()) for t in teams],
                        "pts_now": table.pts.to_numpy(), "gd": table.gd.to_numpy(), "pos_now": table.pos.to_numpy(),
                        "exp_pts": P.mean(0), "p10": np.percentile(P, 10, 0),
                        "p90": np.percentile(P, 90, 0), "exp_pos": pos.mean(0),
                        "p_title": (pos == 1).mean(0), "p_top4": (pos <= 4).mean(0), "p_top5": (pos <= 5).mean(0),
                        "p_releg": (pos > T - 3).mean(0), "att": [L["att"].get(t, 0.0) for t in teams], "def": [L["def"].get(t, 0.0) for t in teams]})
    out["pos_dist"] = [list(np.round([(pos[:, i] == k).mean() for k in range(1, T + 1)], 4)) for i in range(T)]
    out = out.sort_values("exp_pts", ascending=False)
    # the same simulated seasons with one team relegated by a points deduction or a ruling (website what-if table)
    what_if = pd.DataFrame({"team": teams, **position_chances(relegate(pos, teams.index(WHAT_IF_TEAM)))})
    last = pd.to_datetime(played.kickoff_time, utc=True).max().tz_localize(None)
    lag = len(played) - len(d)
    note = (f"team ratings as of {m0.t.max():%d %b}; the {lag} result{'s' if lag != 1 else ''} since "
            f"{'are' if lag != 1 else 'is'} in the table only") if lag else None
    meta = {"season": season, "as_of": str(pd.Timestamp.now().floor("min")), "as_of_ratings": str(m0.t.max()),
            "last_result": str(last), "sigma": sigma, "n_sims": n_sims, "matches_played": len(played),
            "matches_rated": len(d), "note": note}
    (OUT / "current_table.json").write_text(json.dumps(
        {"meta": meta, "teams": out.to_dict("records"),
         "what_if_relegated": {"team": WHAT_IF_TEAM, "teams": what_if.to_dict("records")}}, indent=1))
    print(meta)
    print(out.drop(columns="pos_dist").round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--current", action="store_true")
    ap.add_argument("--sigma", type=float, default=None, help="rating noise for --current (from the backtest)")
    ap.add_argument("--match", action="store_true")
    ap.add_argument("--backtest", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--sigmas", default="0,0.15,0.3,0.45,0.6")
    ap.add_argument("--sims", type=int, default=4000)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if a.match:
        m, _ = replay_all()
        run_match(m)
    if a.backtest:
        summarise(run_backtest([float(x) for x in a.sigmas.split(",")], a.sims))
    if a.summary:
        summarise(pd.read_csv(OUT / "season_backtest.csv"))
    if a.current:
        run_current(a.sigma, a.sims)


if __name__ == "__main__":
    main()
