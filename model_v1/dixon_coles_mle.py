"""
Weighted-MLE Dixon-Coles benchmark model (Stage 4).

This is the "direct competitor" the literature review calls for: attack/
defence strengths fit by weighted maximum likelihood (Maher 1982 / Dixon &
Coles 1997 / Ley, Van de Wiele & Van Eetvelde 2019) on a trailing,
exponentially time-decayed window of matches, rather than the pi-rating's
online recursive update. v1's dual pi-rating model must beat this
out-of-sample to justify the extra complexity of an online rating system.

Fitting: independent-Poisson log-linear model
    log(lambda_home) = mu + home + attack[home] - defence[away]
    log(lambda_away) = mu +        attack[away] - defence[home]
fit by weighted MLE with an analytic gradient (the Poisson canonical-link
gradient d NLL/d(log lambda) = lambda - goals makes this cheap and exact),
plus a small L2 ridge on attack/defence for identifiability (equivalent to
a soft sum-to-zero constraint) since Dixon-Coles style models are only
identified up to a constant shift between attack and defence scales.

rho (Dixon-Coles low-score dependence) is fit afterwards by a 1D grid
search on the same weighted sample -- the same two-step approach used for
v1, and standard practice since tau only perturbs four low-score cells.

Weighting: w = 0.5 ** (days_before / half_life_days), half_life_days=390
per Ley et al.'s optimum for the Premier League. Matches are restricted to
a trailing window (default 3 years) purely to bound compute -- weights
beyond that are small but not literally zero, which is a known
approximation, not the textbook infinite-history exponential decay.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize


def _tau(x, y, lam, mu, rho):
    if x == 0 and y == 0:
        return 1 - lam * mu * rho
    if x == 0 and y == 1:
        return 1 + lam * rho
    if x == 1 and y == 0:
        return 1 + mu * rho
    if x == 1 and y == 1:
        return 1 - rho
    return 1.0


def fit_dixon_coles_mle(league_df: pd.DataFrame, as_of_date, half_life_days: float = 390.0,
                         window_days: float = 1095.0, l2: float = 1e-3):
    """Fit weighted-MLE Dixon-Coles attack/defence/home/rho using only matches
    strictly before `as_of_date` (no lookahead)."""
    sub = league_df[(league_df["date"] < as_of_date) &
                     (league_df["date"] >= as_of_date - pd.Timedelta(days=window_days))].copy()
    if len(sub) < 30:
        return None  # not enough history to fit meaningfully

    teams = sorted(set(sub["home_team"]) | set(sub["away_team"]))
    idx = {t: i for i, t in enumerate(teams)}
    n = len(teams)

    home_idx = sub["home_team"].map(idx).to_numpy()
    away_idx = sub["away_team"].map(idx).to_numpy()
    gh = sub["home_goals"].to_numpy(dtype=float)
    ga = sub["away_goals"].to_numpy(dtype=float)
    days_before = (as_of_date - sub["date"]).dt.total_seconds().to_numpy() / 86400.0
    w = 0.5 ** (days_before / half_life_days)

    mu0 = float(np.log(np.concatenate([gh, ga]).mean() + 1e-6))

    def unpack(x):
        att = x[0:n]
        d = x[n:2 * n]
        mu, home = x[2 * n], x[2 * n + 1]
        return att, d, mu, home

    def nll_grad(x):
        att, d, mu, home = unpack(x)
        log_lh = mu + home + att[home_idx] - d[away_idx]
        log_la = mu + att[away_idx] - d[home_idx]
        lh = np.exp(log_lh)
        la = np.exp(log_la)

        nll = np.sum(w * (lh - gh * log_lh)) + np.sum(w * (la - ga * log_la))
        nll += l2 * (np.sum(att ** 2) + np.sum(d ** 2))

        res_h = w * (lh - gh)  # d NLL / d(log lambda_home)
        res_a = w * (la - ga)

        g_att = np.zeros(n)
        g_def = np.zeros(n)
        np.add.at(g_att, home_idx, res_h)
        np.add.at(g_def, away_idx, -res_h)
        np.add.at(g_att, away_idx, res_a)
        np.add.at(g_def, home_idx, -res_a)
        g_att += 2 * l2 * att
        g_def += 2 * l2 * d

        g_mu = res_h.sum() + res_a.sum()
        g_home = res_h.sum()

        grad = np.concatenate([g_att, g_def, [g_mu, g_home]])
        return nll, grad

    x0 = np.zeros(2 * n + 2)
    x0[2 * n] = mu0
    x0[2 * n + 1] = 0.2

    res = minimize(nll_grad, x0, jac=True, method="L-BFGS-B",
                    options={"maxiter": 300, "ftol": 1e-9})
    att, d, mu, home = unpack(res.x)

    # rho: 1D grid search on the same weighted sample
    lam_all = np.exp(mu + home + att[home_idx] - d[away_idx])
    mu_all = np.exp(mu + att[away_idx] - d[home_idx])

    def neg_wll_rho(rho):
        ll = 0.0
        for i in range(len(sub)):
            x, y = int(gh[i]), int(ga[i])
            if x <= 1 and y <= 1:
                t = _tau(x, y, lam_all[i], mu_all[i], rho)
                if t <= 0:
                    return 1e12
                ll += w[i] * np.log(t)
        return -ll

    rhos = np.linspace(-0.30, 0.10, 41)
    best_rho = rhos[int(np.argmin([neg_wll_rho(r) for r in rhos]))]

    return {
        "teams": {t: {"attack": float(att[idx[t]]), "defence": float(d[idx[t]])} for t in teams},
        "mu": float(mu),
        "home": float(home),
        "rho": float(best_rho),
        "n_matches": len(sub),
    }


def dc_predict(fit: dict, home: str, away: str):
    teams = fit["teams"]
    att_h = teams.get(home, {}).get("attack", 0.0)
    def_h = teams.get(home, {}).get("defence", 0.0)
    att_a = teams.get(away, {}).get("attack", 0.0)
    def_a = teams.get(away, {}).get("defence", 0.0)
    lam = np.exp(fit["mu"] + fit["home"] + att_h - def_a)
    mu_ = np.exp(fit["mu"] + att_a - def_h)
    return lam, mu_
