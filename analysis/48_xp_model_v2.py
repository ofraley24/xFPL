#!/usr/bin/env python3
"""xP model v2 (live from gameweek 18 of 2026-27 through 49_forecast_v2.py; v3 and v4 build on it). Builds on 13_xp_model.py; docs/MODEL_V2.md.

Changes against 13, each switchable (Cfg) so that it can be ablated:
  sub     goal, assist, conceded and own-goal rates get a substitute indicator and a substitute-specific minutes slope.
          13 fits one minutes slope to starters and substitutes together, which biases both.
  ict     goals: lagged share of the team's FPL threat (90 and 365 d); assists: creativity and threat shares (365 d)
  bonus   the ranking score also sees minutes, red cards, missed penalties, own goals, team rates and the player's
          lagged influence, creativity and threat per 90 (separates base BPS from BPS earned by goals)
  mins    minutes given a start: strongly regularised boosting averaged with a recency-weighted logit (13's overfits)
  dc      defensive contributions: counts under one definition for every season (dc_features), 200-day player history, training
          seasons weighted with a half-life of 1.5 seasons (off by default: the 2025-26 confirmation ran without it; LIVE has it)
  lam     team rates: pi-rating rate^0.25 x market-lagged rate^0.75 (ratings fitted to PAST matches' odds; research/lib_team)
Substitute minutes: `fit_sub_minutes` (buckets from a small model, minutes within a bucket from SUBSTITUTES; 13/31 draw
them from starters, about 33% too long in the 1-14 minute bucket).
xP itself is computed with control variates (exact conditional means of goals, assists, penalties, saves and cards replace their
sampled ones), which removes most of the simulation noise from the reported mean.
"""
import importlib.util
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize
from scipy.special import digamma, gammaln
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
_s = importlib.util.spec_from_file_location("x13", ROOT / "analysis" / "13_xp_model.py")
X13 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(X13)
_s = importlib.util.spec_from_file_location("b01", ROOT / "analysis" / "01_build_scorer_assist_dataset.py")
B01 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(B01)
POS, K = X13.POS, X13.K


@dataclass(frozen=True)
class Cfg:
    sub: bool = True
    ict: bool = True
    bonus: bool = True
    mins: bool = True
    lam: bool = True
    cal: bool = True
    dc: bool = False


LIVE = Cfg(dc=True)
LIVE_NOLAM = Cfg(dc=True, lam=False)     # fallback when no recent match odds are available


SUB = ["sub", "sub_lm"]


def specs(c):
    g = {k: dict(v, x=list(v["x"])) for k, v in X13.GLM_SPECS.items()}
    if c.ict:
        g["goal_open"]["x"] += ["thr_F365", "thr_F90"]
        g["assist"]["x"] += ["cre_F365", "thr_F365"]
    if c.sub:
        for k in ("goal_open", "assist", "conceded", "own_goal"):
            g[k]["x"] += SUB
    return g


def set_team_rates(d, on):
    """Replace the pi-rating team rates (and what derives from them) by the combined ones (lam_f, lam_a)."""
    if on:
        d = d.assign(xg_for_pi=d.lam_f, xg_against_pi=d.lam_a)
        d["log_lamf"], d["log_lama"] = np.log(d.lam_f), np.log(d.lam_a)
        d["supremacy"], d["total_goals"] = d.lam_f - d.lam_a, d.lam_f + d.lam_a
    return d


ICT = {"thr_F365": ("F365_threat", "F365_team_threat", 1, 60), "thr_F90": ("F90_threat", "F90_team_threat", 1, 60),
       "cre_F365": ("F365_creativity", "F365_team_creativity", 1, 60),
       "inf90": ("F365_influence", "F365_min", 90, 5), "cre90": ("F365_creativity", "F365_min", 90, 5),
       "thr90": ("F365_threat", "F365_min", 90, 5)}


def priors(tr):
    p, a = X13.priors(tr), tr[tr.minutes > 0]
    for k, (n, m, sc, _) in ICT.items():
        g = a.groupby("position")[[n, m]].sum()
        p[k] = (sc * g[n] / g[m].clip(lower=1e-9)).to_dict()
    return p


def features(d, pri, kmap):
    E, S = X13.eb_features(d, kmap)
    F = pd.concat([X13.fixed_features(d, pri), E], axis=1)
    for k, (n, m, sc, k0) in ICT.items():
        F[k] = np.log(np.clip((d[n] + d.position.map(pri[k]).to_numpy(float) * k0) / (d[m] / sc + k0), 1e-5, None))
    return F, S


# ------------------------------------------------------------------ minutes
def _full(m, X):
    P = np.zeros((len(X), K))
    P[:, m.classes_] = m.predict_proba(X)
    return P


def _gb(X, y, w, iters, seed=0):
    return HistGradientBoostingClassifier(max_iter=iters, learning_rate=.04, max_leaf_nodes=6, min_samples_leaf=300,
                                          l2_regularization=10, random_state=seed).fit(X, y, sample_weight=w)


def recency(season, ts, hl=2.0):
    return .5 ** ((int(ts[:4]) - 1 - season.str[:4].astype(int)).to_numpy() / hl)


FEATS = X13.MIN_FEATS + X13.START_FEATS


def fit_minutes(st, ts, rng, B=X13.B_MIN):
    """B fixture-bootstrap members of (small trees + recency-weighted logit) / 2."""
    fx = pd.factorize(st.season + "_" + st.fixture.astype(str))[0]
    w, out = recency(st.season, ts), []
    for b in range(B):
        k = np.bincount(rng.integers(0, fx.max() + 1, fx.max() + 1), minlength=fx.max() + 1)[fx].astype(float)
        i = np.flatnonzero(k > 0)
        X, y, wi = st[FEATS].iloc[i], st.bucket.to_numpy()[i], (k * w)[i]
        lr = make_pipeline(StandardScaler(), LogisticRegression(C=.02, max_iter=200, tol=1e-2))
        lr.fit(np.nan_to_num(X.to_numpy(float)), y, logisticregression__sample_weight=wi)
        out.append((_gb(X, y, wi, 120, b), lr))
    return out


def predict_minutes(members, te):
    X, Z = te[FEATS], np.nan_to_num(te[FEATS].to_numpy(float))
    return np.stack([.5 * _full(g, X) + .5 * _full(l, Z) for g, l in members])


def fit_sub_minutes(tr, ts):
    q = tr[(tr.started == 0) & (tr.minutes > 0)]
    m = _gb(q[FEATS], q.bucket, recency(q.season, ts), 100)
    return {"model": m, "vals": {k: q.minutes[q.bucket == k].to_numpy(float) for k in range(1, K)}}


# ------------------------------------------------------------------ bonus
def bonus_x(cfg, base, mins, red, miss, og, stat):
    """13's design plus the new columns; `base` from X13.bonus_design, stat = (lamf, lama, inf, cre, thr) arrays."""
    if not cfg.bonus:
        return base
    e = mins / 90
    return np.concatenate([base, np.stack([e, (mins >= 90).astype(float), red, miss, og, *stat], -1)], -1)


STAT = ["log_lamf", "log_lama", "inf90", "cre90", "thr90"]


def fit_bonus(a, F, cfg, rng):
    a = a[a.minutes > 0]
    fit = X13.fit_bonus(a, F, True, rng)
    if not cfg.bonus:
        return fit
    a = a[a.started == 1]
    B, fx = X13.bonus_rows(a, F)
    f = lambda c: a[c].to_numpy(float)
    FF = pd.concat([a[["log_lamf", "log_lama"]], F.loc[a.index, ["inf90", "cre90", "thr90"]]], axis=1)
    mu = FF.mean()
    X = bonus_x(cfg, B, f("minutes"), f("red_cards"), f("penalties_missed"), f("own_goals"), list((FF - mu).to_numpy().T))
    b, cov = X13.fit_pl(X, fx, f("bps") + rng.random(len(a)) * 1e-3)
    return {**fit, "beta": b, "cov": cov, "mu": mu}


# ------------------------------------------------------------------ defensive contributions (docs/MODEL_V2.md)
DC_HL, DC_SEASON_HL, DC_K = 200., 1.5, 5.


def dc_features(d, hist):
    """dc_y, D200_num, D200_min for appearances `d` (sorted here; rows with minutes 0 / NaN count as future rows).
    hist: counts under today's definitions up to 2024-25 (season, element, fixture, cbi, tackles, recoveries); FPL's own counts
    are used from 2025-26 (its 2016-19 `tackles` is a different, smaller count). NaN dc_y = not recorded."""
    k = ["season", "element", "fixture"]
    x = d[k + ["code", "round", "position", "kickoff_time", "minutes"]].copy()
    x["_i"] = np.arange(len(x))
    new = (d.season >= "2025-26").to_numpy()
    f = d[["clearances_blocks_interceptions", "tackles", "recoveries"]].astype(float).to_numpy()
    h = x[k].merge(hist, on=k, how="left", validate="1:1")[["cbi", "tackles", "recoveries"]].to_numpy(float)
    c = np.where(new[:, None], f, h)
    y = c[:, 0] + c[:, 1] + np.where(x.position == "DEF", 0., c[:, 2])
    ok = ~np.isnan(c).any(1) & (x.minutes.fillna(0) > 0).to_numpy() & (x.position != "GKP").to_numpy()
    x["dc_y"], x["n"], x["m"] = np.where(ok, y, np.nan), np.where(ok, np.nan_to_num(y), 0.), np.where(ok, x.minutes.fillna(0), 0.)
    x = x.sort_values(["code", "kickoff_time", "fixture"]).reset_index(drop=True)
    day = ((x.kickoff_time - pd.Timestamp("2010-01-01")).dt.total_seconds() / 86400).to_numpy()
    pre, _, _ = B01.decayed_pre(x.code.to_numpy(np.int64), day, x[["n", "m"]].to_numpy(float), DC_HL)
    g = x.groupby(["code", "season", "round"], sort=False)       # double gameweek: the first fixture's state, decayed on
    later = (g.cumcount() > 0).to_numpy()
    dt = (x.kickoff_time - g.kickoff_time.transform("first")).dt.total_seconds().to_numpy() / 86400
    for j, c_ in enumerate(("D200_num", "D200_min")):
        v = pd.Series(pre[:, j])
        x[c_] = np.where(later, v.groupby([x.code, x.season, x["round"]]).transform("first") * .5 ** (dt / DC_HL), v)
    x = x.sort_values("_i")
    return pd.DataFrame({c_: x[c_].to_numpy() for c_ in ("dc_y", "D200_num", "D200_min")}, index=d.index)


def dc_design(df, prior):
    pr = df.position.map(prior).fillna(1.).to_numpy(float)
    return np.column_stack([np.ones(len(df)), df.position == "MID", df.position == "FWD",
                            np.log((df.D200_num + pr * DC_K) / (df.D200_min / 90 + DC_K)), df.log_lamf, df.log_lama, df.home]).astype(float)


def _dc_nll(p, X, y, off, w):
    a = np.exp(p[-1])
    mu, r = np.exp(np.clip(X @ p[:-1] + off, -20, 6)), 1 / a
    f = -(w * (gammaln(y + r) - gammaln(r) + r * np.log(r / (r + mu)) + y * np.log(mu / (r + mu)))).sum()
    dr = w * (digamma(y + r) - digamma(r) + np.log(r / (r + mu)) + 1 - (r + y) / (r + mu))
    return f, np.r_[-(X.T @ (w * (y - mu) / (1 + a * mu))), (dr * r).sum()]


def fit_dc(d, ts):
    """Weighted negative binomial; same output layout as 13.fit_dc (..., log_minutes slope, alpha)."""
    a = d[d.dc_y.notna()]
    w = recency(a.season, ts, DC_SEASON_HL)
    prior = ((a.dc_y * w).groupby(a.position).sum() / (a.e * w).groupby(a.position).sum()).to_dict()
    lm, y = np.log(a.e.to_numpy(float)), a.dc_y.to_numpy(float)
    X = np.c_[dc_design(a, prior), lm]
    r = minimize(_dc_nll, np.zeros(X.shape[1] + 1), args=(X, y, lm, w), jac=True, method="L-BFGS-B",
                 options={"maxiter": 2000, "ftol": 1e-13, "gtol": 1e-6 * len(a) ** .5})
    p, n = r.x, len(r.x)
    Hs = np.zeros((n, n))
    for i in range(n):
        e = np.zeros(n)
        e[i] = 1e-4
        Hs[i] = (_dc_nll(p + e, X, y, lm, w)[1] - _dc_nll(p - e, X, y, lm, w)[1]) / 2e-4
    cov = np.linalg.inv((Hs + Hs.T) / 2)
    J = np.r_[np.ones(n - 1), np.exp(p[-1])]                      # log alpha -> alpha
    return {"beta": np.r_[p[:-1], np.exp(p[-1])], "cov": cov * J[:, None] * J, "prior": prior, "n": len(a), "v2": True}


# ------------------------------------------------------------------ fit
def fit_glm(df, spec):
    gk = df[df.position == "GKP"]
    if spec.get("exclude_gk"):
        df = df[df.position != "GKP"]
    X = sm.add_constant(df[spec["x"]].astype(float), has_constant="add")
    if spec.get("logmin", True):
        X["log_minutes"] = np.log(df.e)
    y = df[spec["y"]].astype(float)
    fam = sm.families.Poisson()
    if spec.get("binary"):
        fam, y = sm.families.Binomial(link=sm.families.links.CLogLog()), (y > 0).astype(float)
    r = sm.GLM(y, X, family=fam, offset=np.log(df.e)).fit()
    out = {"names": list(X.columns), "beta": r.params.to_numpy(), "cov": r.cov_params().to_numpy()}
    if spec.get("exclude_gk"):
        out["gk_rate"] = (gk[spec["y"]].sum() + .5) / (gk.e.sum() + 50.)
    return out


def fit_season(d, ts, H, cfg=Cfg(), pool=None, minutes=True):
    """d: prepared rows incl. the extra columns (05_extra), any seasons; only seasons < ts are used."""
    d = set_team_rates(d[d.season < ts], cfg.lam)
    rng = np.random.default_rng(X13.SEED + 7 * int(ts[:4]) + 10)
    pri, kmap = priors(d), X13.estimate_k_full(H, int(ts[:4]) - 1)
    app = d[d.minutes > 0].assign(sub=lambda x: 1. - x.started, sub_lm=lambda x: (1. - x.started) * np.log(x.e))
    F, _ = features(app, pri, kmap)
    A = pd.concat([app, F], axis=1)
    fits = {}
    for k, s in specs(cfg).items():
        r = A if s["rows"] == "app" else A[A.position == "GKP"]
        fits[k] = fit_glm(r[r[s["y"]].notna()], s)
    st = d[d.started == 1]
    M = {"season": ts, "cfg": cfg, "pri": pri, "kmap": kmap, "fits": fits, "s_team": X13.team_sigma(d),
         "bonus": fit_bonus(app, F, cfg, np.random.default_rng(X13.SEED + int(ts[:4]))),
         "conv_ab": (app.tgt_pen_goals.sum() + 1, app.tgt_pen_att.sum() - app.tgt_pen_goals.sum() + 1),
         "vals": {k: st.minutes[st.bucket == k].to_numpy(float) for k in range(1, K)},
         "dc": (fit_dc(d, ts) if cfg.dc else X13.fit_dc(d)) if ts >= "2025-26" else None, "cal": None, "minutes": None, "sub_minutes": None}
    if minutes:
        M["minutes"] = fit_minutes(st, ts, rng) if cfg.mins else X13.fit_minutes(st, rng, FEATS)
        M["sub_minutes"] = fit_sub_minutes(d, ts)
    if cfg.cal and pool is not None and len(pool):
        p = pool[pool.season < ts]
        if len(p):
            M["cal"] = {"goal_open": X13.fit_calibration(p, "ehat_goal_open", "tgt_np_goals", "spline"),
                        "assist": X13.fit_calibration(p, "ehat_assist", "assists", "spline")}
    return M


# ------------------------------------------------------------------ predict
def minutes_probs(M, te):
    """(B, n, K) bucket probabilities: rows with sub = 1 get the substitute model."""
    P = predict_minutes(M["minutes"], te) if M["cfg"].mins else X13.predict_minutes(M["minutes"], te, FEATS)
    s = te["sub"].to_numpy() == 1
    if s.any():
        Q = _full(M["sub_minutes"]["model"], te.loc[s, FEATS])
        Q[:, 0] = 0
        P[:, s] = Q / Q.sum(1, keepdims=True)
    return P


def predict_rows(M, te, rng, Pmin=None, J=40, R=25, want_pmf=False):
    """Simulate rows te (whole fixtures; optional column `sub` = 1 for a row that comes on as a substitute)."""
    cfg, idx = M["cfg"], te.index
    te = set_team_rates(te, cfg.lam)
    te = te.assign(sub=te["sub"] if "sub" in te else 0., const=1.)
    Pmin = minutes_probs(M, te) if Pmin is None else Pmin
    o = np.argsort(te.fixture.to_numpy(), kind="stable")
    te, Pmin = te.iloc[o], Pmin[:, o]
    F, S = features(te, M["pri"], M["kmap"])
    X = pd.concat([te, F], axis=1)
    X = X.loc[:, ~X.columns.duplicated()]
    n, sub = len(te), te["sub"].to_numpy(float)
    vals = [M["vals"], M["sub_minutes"]["vals"] if M["sub_minutes"] else M["vals"]]
    # calibration index: expected count at the point estimates
    ehat = {}
    for k in ("goal_open", "assist"):
        e = np.zeros(n)
        for s in (0, 1):
            m = sub == s
            if m.any():
                mb = np.array([0.] + [v.mean() if len(v) else 1. for v in (vals[s][q] for q in range(1, K))])
                f = M["fits"][k]
                nm, b = list(f["names"]), f["beta"].copy()
                if "sub_lm" in nm:                       # fold the substitute slope into the minutes slope
                    b[nm.index("log_minutes")] += s * b[nm.index("sub_lm")]
                    keep = [i for i, c in enumerate(nm) if c != "sub_lm"]
                    f = {**f, "names": [nm[i] for i in keep], "beta": b[keep]}
                e[m] = X13.expected_hat(f, X[m], Pmin.mean(0)[m], mb)
        ehat[k] = e
    cal = {k: (v["params"], v["cov"], X13.calibration_basis(v, ehat[k])) for k, v in (M["cal"] or {}).items()}
    fx, home, pos = te.fixture.to_numpy(), te.was_home.to_numpy().astype(int), te.position.to_numpy()
    dcX = None if not M["dc"] else dc_design(te, M["dc"]["prior"]) if M["dc"].get("v2") else X13.dc_design(te, M["dc"]["prior"]).to_numpy()
    y = te.total_points.to_numpy(float) if "total_points" in te else np.full(n, np.nan)
    keys = ["xp", "xp_mc", "var_total", "var_epi", "cdf_lo", "cdf_hi", "e_minutes", "e_goals", "e_assists", "e_cs", "e_bonus", "e_yellow",
            "e_saves_pts", "e_dc", "e_gc_pts", "p60"]
    if want_pmf:      # everything the forecast file carries (counted from the same draws: the random stream is unchanged)
        keys += ["q10", "q25", "q50", "q75", "q90", "p_ge2", "p_ge5", "p_ge10", "e_app", "e_red", "e_og", "e_pen_miss", "e_pen_saved",
                 "p_g1", "p_g2", "p_a1", "p_b1", "p_b3", "p_sv1", "p_cs", "p_cs_team"]
    out = {k: np.zeros(n) for k in keys}
    pmf = np.zeros((n, X13.PMF_HI - X13.PMF_LO + 1), np.float32) if want_pmf else None
    cut, cur = [], 0
    for b in list(np.flatnonzero(fx[1:] != fx[:-1]) + 1) + [n]:
        if b - cur >= 400 or b == n:
            cut.append(slice(cur, b))
            cur = b
    st = X[STAT].to_numpy(float) - M["bonus"]["mu"][STAT].to_numpy() if cfg.bonus else None
    for sl in cut:
        x, nn, p_ = X.iloc[sl], sl.stop - sl.start, pos[sl]
        eb = {c: (S[c].to_numpy()[sl][:, None] * rng.standard_normal((nn, J)), S[c].to_numpy()[sl][:, None]) for c in X13.EB_COLS}
        tk, ok = fx[sl] * 2 + home[sl], fx[sl] * 2 + 1 - home[sl]
        ks = np.unique(np.r_[tk, ok])
        Z = M["s_team"] * rng.standard_normal((len(ks), J))
        ln = {"log_lamf": (Z[np.searchsorted(ks, tk)], M["s_team"]), "log_lama": (Z[np.searchsorted(ks, ok)], M["s_team"])}
        eta = {}
        for k, f in M["fits"].items():
            be = X13.draw_beta(f, rng, J)
            nm = f["names"]
            q = {**f}
            slm = np.zeros(J)
            if "sub_lm" in nm:
                i = nm.index("sub_lm")
                slm, be = be[:, i], np.delete(be, i, 1)
                q["names"] = [c for c in nm if c != "sub_lm"]
            et, blm = X13.rate_matrix(q, x, be, eb, ln)
            eta[k] = (et, 1 + blm[None] + sub[sl][:, None] * slm[None])
        P = Pmin[np.arange(J) % len(Pmin)][:, sl].transpose(1, 0, 2)
        bk = (rng.random((nn, J, R))[..., None] > P.cumsum(-1)[:, :, None]).sum(-1).clip(0, K - 1)
        mins = np.zeros((nn, J, R))
        for s in (0, 1):
            rs = np.flatnonzero(sub[sl] == s)
            for k in range(1, K):
                if len(rs):
                    m_ = np.zeros(bk.shape, bool)
                    m_[rs] = bk[rs] == k
                    v = vals[s][k]
                    if m_.any():
                        mins[m_] = rng.choice(v if len(v) else np.array([90.]), size=m_.sum())
        played = mins > 0
        loge = np.log(np.where(played, mins, 90.) / 90)
        gk = (p_ == "GKP")[:, None, None]

        def lam(k):
            et, sl_ = eta[k]
            v = np.where(played, np.exp(et[:, :, None] + sl_[:, :, None] * loge), 0.)
            if "gk_rate" in M["fits"][k]:
                v = np.where(gk, M["fits"][k]["gk_rate"] * mins / 90, v)
            if k in cal:
                g = cal[k][2][sl] @ rng.multivariate_normal(cal[k][0], cal[k][1], size=J).T
                v = v * np.exp(g - np.log(np.clip(ehat[k][sl], 1e-6, None))[:, None])[:, :, None]
            return np.minimum(v, 20.)

        conv = rng.beta(*M["conv_ab"], size=J)[None, :, None]
        lg, lp, la = lam("goal_open"), lam("pen_att"), lam("assist")
        pa = rng.poisson(lp)
        pg = rng.binomial(pa, np.broadcast_to(conv, pa.shape))
        goals, miss, ast = rng.poisson(lg) + pg, pa - pg, rng.poisson(la)
        full = np.minimum(np.exp(eta["conceded"][0]), 20.)
        starters_rate = full if not cfg.sub else np.minimum(np.exp(eta["conceded"][0] - sub[sl][:, None] * 0), 20.)
        _, first, inv = np.unique(tk, return_index=True, return_inverse=True)
        # one full-match draw per team, from a starter's row (a substitute's rate carries the substitute term)
        so = np.lexsort((sub[sl], tk))
        fs = so[np.r_[True, tk[so][1:] != tk[so][:-1]]]
        base = starters_rate[fs]
        C = rng.poisson(np.broadcast_to(base[:, :, None], (len(fs), J, R)))[inv]
        conc = rng.binomial(C, np.clip(lam("conceded") / base[inv][:, :, None], 0, 1))
        ls, lps = np.where(gk, lam("saves"), 0), np.where(gk, lam("pen_saved"), 0)
        sv, ps = rng.poisson(ls), rng.poisson(lps)
        ly, lr, lo = lam("yellow"), lam("red"), lam("own_goal")
        yel, red, og = (rng.poisson(ly) > 0).astype(int), (rng.poisson(lr) > 0).astype(int), rng.poisson(lo)
        m60 = (mins >= 60).astype(int)
        cs = m60 * (conc == 0)
        bc = lambda v: np.broadcast_to(np.asarray(v, float)[:, None, None], goals.shape)
        B = X13.bonus_design(goals, ast, cs, m60, sv // 3, conc, ps, yel, bc(p_ == "DEF"), bc(p_ == "MID"), bc(p_ == "FWD"),
                             bc(F.log_bps90.to_numpy()[sl]))
        gam = rng.multivariate_normal(M["bonus"]["beta"], M["bonus"]["cov"], size=J, method="cholesky")
        if cfg.bonus:
            B = bonus_x(cfg, B, mins, red, miss, og, [bc(v) for v in st[sl].T])
        sc = np.einsum("njrp,jp->njr", B, gam) + rng.gumbel(size=goals.shape)
        bon = X13.allocate_bonus(sc, fx[sl], played, rng.random((X13.N_SLOT - 1, J, R)), rng.random((X13.N_SLOT, J, R)),
                                 M["bonus"]["tie"], M["bonus"]["sub"])
        gp = np.vectorize(X13.RULES["goal"].get)(p_)[:, None, None]
        if M["season"] >= "2026-27":
            gp = np.where(gk, 10, gp)
        cp, cc = (np.vectorize(X13.RULES[r].get)(p_)[:, None, None] for r in ("cs", "gc_per2"))
        dc = np.zeros(goals.shape, int)
        if dcX is not None:
            g_ = rng.multivariate_normal(M["dc"]["beta"], M["dc"]["cov"], size=J, method="cholesky")
            mu = np.where(played, np.exp(np.clip(np.nan_to_num(dcX[sl] @ g_[:, :-2].T, nan=-20.)[:, :, None]
                                                 + (1 + g_[:, -2])[None, :, None] * loge, -20, 5)), 0.)
            nb = np.broadcast_to((1 / np.clip(g_[:, -1], 1e-3, None))[None, :, None], mu.shape)
            dc = ((rng.negative_binomial(nb, nb / (nb + mu)) >= np.where(p_ == "DEF", 10, 12)[:, None, None]) & played & ~gk).astype(int)
        pts = (played + m60 + gp * goals + 3 * ast + cp * cs + cc * (conc // 2) + sv // 3 + 5 * ps - 2 * miss - yel - 3 * red
               - 2 * og + bon + 2 * dc)
        fl = pts.reshape(nn, -1)
        mn = lambda v: np.asarray(v, float).reshape(nn, -1).mean(1)
        # control variates: sampled counts replaced by their conditional means
        adj = (mn(gp * (lg - (goals - pg))) + mn((gp + 2) * (lp * conv - pg)) - 2 * mn(lp - pa) + 3 * mn(la - ast) + 5 * mn(lps - ps)
               - mn(-np.expm1(-ly) - yel) - 3 * mn(-np.expm1(-lr) - red) - 2 * mn(lo - og))
        out["xp_mc"][sl], out["xp"][sl] = fl.mean(1), fl.mean(1) + adj
        out["var_total"][sl] = fl.var(1)
        out["var_epi"][sl] = np.maximum(pts.mean(2).var(1) - pts.var(2).mean(1) / R, 0)
        ya = y[sl][:, None]
        out["cdf_lo"][sl], out["cdf_hi"][sl] = (fl < ya).mean(1), (fl <= ya).mean(1)
        for k, v in (("e_minutes", mins), ("e_goals", lg + lp * conv), ("e_assists", la), ("e_cs", cs), ("e_bonus", bon),
                     ("e_yellow", yel), ("e_saves_pts", sv // 3), ("e_dc", dc), ("e_gc_pts", cc * (conc // 2)), ("p60", m60)):
            out[k][sl] = mn(v)
        if want_pmf:
            for q in (10, 25, 50, 75, 90):
                out[f"q{q}"][sl] = np.percentile(fl, q, axis=1)
            for q in (2, 5, 10):
                out[f"p_ge{q}"][sl] = (fl >= q).mean(1)
            for k, v in (("e_app", played + m60), ("e_red", red), ("e_og", og), ("e_pen_miss", miss), ("e_pen_saved", ps),
                         ("p_g1", goals >= 1), ("p_g2", goals >= 2), ("p_a1", ast >= 1), ("p_b1", bon >= 1), ("p_b3", bon >= 3),
                         ("p_sv1", sv >= 3)):
                out[k][sl] = mn(v)
            # clean sheets in closed form, as 13.simulate_fold: goals conceded on the pitch ~ Poisson(min(rate(minutes), full match))
            ec, sc_ = eta["conceded"]
            fm, pcs = base[inv], np.zeros((nn, J))
            for s in (0, 1):
                rs = np.flatnonzero(sub[sl] == s)
                for k in range(1, K):
                    v, cnt = np.unique(vals[s][k], return_counts=True)
                    w = np.where(v >= 60, cnt / max(cnt.sum(), 1), 0.)
                    if len(rs) and w.any():
                        lv = np.minimum(np.exp(ec[rs][:, :, None] + sc_[rs][:, :, None] * np.log(v / 90)), 20.)
                        pcs[rs] += P[rs][:, :, k] * (np.exp(-np.minimum(lv, fm[rs][:, :, None])) * w).sum(-1)
            out["p_cs"][sl], out["p_cs_team"][sl] = pcs.mean(1), np.exp(-fm).mean(1)
            c_ = np.zeros((nn, pmf.shape[1]))
            np.add.at(c_, (np.repeat(np.arange(nn), fl.shape[1]), (np.clip(fl, X13.PMF_LO, X13.PMF_HI) - X13.PMF_LO).ravel()), 1)
            pmf[sl] = c_ / fl.shape[1]
    res = pd.DataFrame({**out, "ehat_goal_open": ehat["goal_open"], "ehat_assist": ehat["assist"]}, index=te.index)
    if want_pmf:
        res["pmf"] = list(pmf)
    return res.loc[idx]
