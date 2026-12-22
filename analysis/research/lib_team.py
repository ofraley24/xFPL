"""Deadline-as-of EPL team strength models for research. Reads only data/research/snap (no 2026-27)."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.special import gammaln

ROOT = Path(__file__).resolve().parents[2]
S = ROOT / "data" / "research" / "snap"
R = ROOT / "data" / "research"
NAME = {"QPR": "Queens Park Rangers", "Man City": "Manchester City", "Man United": "Manchester United", "Newcastle": "Newcastle United",
        "Nott'm Forest": "Nottingham Forest", "West Brom": "West Bromwich Albion", "Wolves": "Wolverhampton Wanderers"}
RHO = -0.045
G = np.arange(11)
TOT = G[:, None] + G[None, :]
LG = gammaln(G + 1)
BCD = [("2020-06-01", "2021-05-16")]


def implied(P):
    """Vectorised Gauss-Newton fit of (log lam_h, log lam_a) to de-margined (H, D, A, O, U)."""
    def q(z):
        lh, la = np.exp(z[:, 0]), np.exp(z[:, 1])
        ph = np.exp(G * z[:, :1] - lh[:, None] - LG); pa = np.exp(G * z[:, 1:] - la[:, None] - LG)
        m = ph[:, :, None] * pa[:, None, :]
        m[:, 0, 0] *= 1 - lh * la * RHO; m[:, 0, 1] *= 1 + lh * RHO; m[:, 1, 0] *= 1 + la * RHO; m[:, 1, 1] *= 1 - RHO
        m /= m.sum((1, 2), keepdims=True)
        lo = np.tril(np.ones((11, 11)), -1)
        return np.stack([(m * lo).sum((1, 2)), np.einsum("nii->n", m), (m * lo.T).sum((1, 2)),
                         (m * (TOT > 2.5)).sum((1, 2)), (m * (TOT < 2.5)).sum((1, 2))], 1)
    z = np.log(np.tile([[1.5, 1.2]], (len(P), 1)))
    for _ in range(25):
        q0 = q(z); h = 1e-5
        J = np.stack([(q(z + [h, 0]) - q0) / h, (q(z + [0, h]) - q0) / h], 2)
        W = 1 / np.clip(q0, 1e-6, None)
        A = np.einsum("nki,nk,nkj->nij", J, W, J); b = np.einsum("nki,nk,nk->ni", J, W, P - q0)
        z = z + np.clip(np.linalg.solve(A, b[..., None])[..., 0], -.5, .5)
    return np.exp(z)


def matches():
    """EPL matches 2014-15 .. 2025-26: Understat goals / npxG with FPL clocks, odds-implied means, FPL ids, deadlines."""
    f = R / "epl_matches.parquet"
    if f.exists():
        return pd.read_parquet(f)
    m = pd.read_parquet(S / "matches.parquet"); m = m[m.league == "EPL"].copy()
    m["season"] = [f"{y}-{(y + 1) % 100:02d}" for y in m.season]
    o = pd.read_parquet(S / "odds.parquet")
    hist = []
    for c in ("1415", "1516"):
        h = pd.read_csv(ROOT / f"data/external/football-data-history/E0_{c}.csv", encoding="latin-1").dropna(subset=["HomeTeam"])
        hist.append(pd.DataFrame({"season": f"20{c[:2]}-{c[2:]}", "home": h.HomeTeam, "away": h.AwayTeam, "hg": h.FTHG, "ag": h.FTAG,
                                  "oh": h.get("BbAvH"), "od": h.get("BbAvD"), "oa": h.get("BbAvA"), "o25": h.get("BbAv>2.5"),
                                  "u25": h.get("BbAv<2.5")}))
    o = pd.concat(hist + [o], ignore_index=True)
    o["home_team"], o["away_team"] = o.home.replace(NAME), o.away.replace(NAME)
    for tag, c in (("pre", ["oh", "od", "oa", "o25", "u25"]), ("close", ["ch", "cd", "ca", "co25", "cu25"])):
        X = 1 / o[c].astype(float)
        ok = X.notna().all(axis=1).to_numpy()
        P = np.c_[X.iloc[:, :3].div(X.iloc[:, :3].sum(axis=1), axis=0), X.iloc[:, 3:].div(X.iloc[:, 3:].sum(axis=1), axis=0)]
        o[f"{tag}_h"] = o[f"{tag}_a"] = np.nan
        o.loc[ok, [f"{tag}_h", f"{tag}_a"]] = implied(P[ok])
    m = m.merge(o[["season", "home_team", "away_team", "hg", "ag", "pre_h", "pre_a", "close_h", "close_a"]],
                on=["season", "home_team", "away_team"], how="left", validate="1:1")
    assert m.hg.notna().all() and ((m.hg == m.home_goals) & (m.ag == m.away_goals)).mean() > .99
    xw = pd.read_parquet(S / "fixture_xw.parquet"); xw["us_date"] = pd.to_datetime(xw.us_date)
    m = m.merge(xw[["season", "fixture", "us_date", "us_home", "us_away", "fpl_kick"]],
                left_on=["season", "home_team", "away_team"], right_on=["season", "us_home", "us_away"], how="left")
    m["t"] = pd.to_datetime(m.fpl_kick).fillna(m.date)
    d = pd.read_parquet(S / "master.parquet", columns=["season", "fixture", "round", "deadline"]).drop_duplicates(["season", "fixture"])
    m = m.merge(d, on=["season", "fixture"], how="left")
    r = pd.read_parquet(S / "ratings.parquet"); r = r[r.was_home.astype(str) == "True"]
    m = m.merge(r[["season", "fixture", "xg_for_pi", "xg_against_pi"]].rename(columns={"xg_for_pi": "pi_h", "xg_against_pi": "pi_a"}),
                on=["season", "fixture"], how="left")
    b = np.zeros(len(m), bool)
    for a, z in BCD:
        b |= m.t.between(a, z).to_numpy()
    m["bcd"] = b
    m = m.sort_values(["t", "home_team"]).reset_index(drop=True)
    m.to_parquet(f)
    return m


def fit_predict(m, y_h, y_a, hl=365., tau_a=.3, tau_d=.3, break_f=1., prom=(-.2, -.2), k_obs=1., deadlines=None, h0=.25, minseason="2016-17",
                horizon=None):
    """Exponentially weighted ridge Poisson attack/defence model, refitted at every gameweek deadline.
    log lam = c + home + att_i - def_j; att, def ~ N(prior, tau^2) with a promoted-team prior mean `prom` for a team's
    spell in the league; weights 0.5^(age/hl) x break_f per season boundary; k_obs scales the information per match.
    Returns (lam_h, lam_a) aligned with m; NaN before minseason. deadlines: as-of time per match (default its own)."""
    seasons = sorted(m.season.unique()); si = m.season.map({s: i for i, s in enumerate(seasons)}).to_numpy()
    teams = {s: set(m[m.season == s].home_team) for s in seasons}
    spell, promo = {}, {}
    n = 0
    for i, s in enumerate(seasons):
        for t in sorted(teams[s]):
            if i and t in teams[seasons[i - 1]]:
                spell[s, t] = spell[seasons[i - 1], t]
            else:
                spell[s, t] = n; promo[n] = i > 0; n += 1
    ih = np.array([spell[s, t] for s, t in zip(m.season, m.home_team)]); ia = np.array([spell[s, t] for s, t in zip(m.season, m.away_team)])
    pr = np.array([promo[i] for i in range(n)])
    M = len(m)
    p = 2 * n + 3                       # att, def, const, home, closed-doors home shift
    X = np.zeros((2 * M, p))
    r = np.arange(M)
    X[r, ih] = 1; X[r, n + ia] = -1; X[r, 2 * n] = 1; X[r, 2 * n + 1] = 1; X[r, 2 * n + 2] = m.bcd
    X[M + r, ia] = 1; X[M + r, n + ih] = -1; X[M + r, 2 * n] = 1
    y = np.r_[np.asarray(y_h, float), np.asarray(y_a, float)]
    prior = np.r_[pr * prom[0], pr * prom[1], np.log(1.35) - h0 / 2, h0, -.15]
    prec = np.r_[np.full(n, 1 / tau_a ** 2), np.full(n, 1 / tau_d ** 2), 1 / .3 ** 2, 1 / .1 ** 2, 1 / .1 ** 2]
    t = m.t.to_numpy(); dl = (m.deadline if deadlines is None else deadlines).to_numpy()
    out = np.full((M, 2), np.nan)
    b = prior.copy()
    todo = pd.Series(np.arange(M))[(m.season >= minseason).to_numpy() & ~pd.isna(dl)]
    for d, idx in todo.groupby(dl[todo.index]).groups.items():
        idx = np.asarray(idx)
        d64 = np.datetime64(d)
        k = np.flatnonzero((t < d64) & ~np.isnan(y[:M]))
        cur = si[idx].max()
        age = (d64 - t[k]) / np.timedelta64(1, "D")
        w = k_obs * .5 ** (age / hl) * break_f ** (cur - si[k])
        keep = w > .01 * k_obs; k, w = k[keep], w[keep]
        kk = np.r_[k, M + k]; ww = np.r_[w, w]
        used = np.flatnonzero((X[kk] != 0).any(0) | (X[np.r_[idx, M + idx]] != 0).any(0))
        XX, yy = X[np.ix_(kk, used)], y[kk]
        bb = b[used]
        for _ in range(6):
            mu = np.exp(XX @ bb)
            g = XX.T @ (ww * (yy - mu)) - prec[used] * (bb - prior[used])
            H = (XX * (ww * mu)[:, None]).T @ XX + np.diag(prec[used])
            st = np.linalg.solve(H, g); bb = bb + st
            if np.abs(st).max() < 1e-5:
                break
        b[used] = bb
        out[idx, 0] = np.exp(X[np.ix_(idx, used)] @ bb); out[idx, 1] = np.exp(X[np.ix_(M + idx, used)] @ bb)
    return out


def ll(y, lam):
    return y * np.log(lam) - lam - gammaln(y + 1)


def score(m, L, seasons):
    k = m.season.isin(seasons).to_numpy()
    return (ll(m.home_goals.to_numpy()[k], L[k, 0]).mean() + ll(m.away_goals.to_numpy()[k], L[k, 1]).mean()) / 2
