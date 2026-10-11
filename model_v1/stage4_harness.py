"""
Stage 4 v1: rolling-origin(-lite) evaluation harness.

Single train/test split (not yet a full multi-origin rolling backtest --
noted as a follow-up): train = matches before CUTOFF, test = matches from
CUTOFF onward. All v1 hyperparameters are refit using ONLY train-period
matches (no leakage), then ratings continue to evolve match-by-match
through the test period using real outcomes as they occur (exactly as a
live deployment would), predicting each test match from state built only
from matches strictly before it.

Benchmarked against a weighted-MLE Dixon-Coles model, refit quarterly
within the test period per league on a trailing decayed window (see
dixon_coles_mle.py) -- this is the literature review's "you must beat this
on RPS" bar for the pi-rating architecture.

Scoring: RPS (Epstein 1969 / Constantinou & Fenton 2012) and log-loss on
the 1X2 outcome, both computed from each model's Dixon-Coles score matrix,
plus a calibration table.
"""
import json
import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from pi_rating_model import PiRatingDixonColesModel, walk_forward_nll
from dixon_coles_mle import fit_dixon_coles_mle, dc_predict, _tau

CUTOFF = pd.Timestamp("2024-08-01")

df = pd.read_csv("matches_unified.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
leagues = sorted(df["league"].unique())
train_df = df[df["date"] < CUTOFF].reset_index(drop=True)
test_df = df[df["date"] >= CUTOFF].reset_index(drop=True)
print(f"train: {len(train_df):,} matches (< {CUTOFF.date()})  test: {len(test_df):,} matches (>= {CUTOFF.date()})")


def rps(probs, outcome_idx, n_classes=3):
    """Ranked Probability Score for an ordered outcome (0=home,1=draw,2=away)."""
    cum_p = np.cumsum(probs)
    cum_o = np.cumsum(np.eye(n_classes)[outcome_idx])
    return np.sum((cum_p - cum_o) ** 2) / (n_classes - 1)


def log_loss_1x2(probs, outcome_idx, eps=1e-12):
    return -np.log(max(probs[outcome_idx], eps))


# ---------------------------------------------------------------------------
# 1) Refit v1 hyperparameters using ONLY train-period matches.
# ---------------------------------------------------------------------------
league_log_means = {
    lg: float(np.log(train_df.loc[train_df.league == lg, ["home_goals", "away_goals"]].mean().mean()))
    for lg in leagues
}
x0 = {"home_adv": 0.25, "scale": 3.0, "alpha": 0.6, "lr_attack": 0.06, "lr_defence": 0.06}
for lg in leagues:
    x0[f"c_{lg}"] = league_log_means[lg] - 0.15
param_order = ["home_adv", "scale", "alpha", "lr_attack", "lr_defence"] + [f"c_{lg}" for lg in leagues]
bounds = []
for p in param_order:
    if p == "home_adv":
        bounds.append((-0.5, 1.0))
    elif p == "scale":
        bounds.append((0.5, 20.0))
    elif p == "alpha":
        bounds.append((0.0, 1.0))
    elif p in ("lr_attack", "lr_defence"):
        bounds.append((0.001, 0.5))
    else:
        bounds.append((-2.0, 2.0))


def fit_v1_train_only(alpha_fixed=None, tag=""):
    free = [p for p in param_order if p != "alpha"] if alpha_fixed is not None else param_order
    vec0 = np.array([x0[p] for p in free])
    b = [bounds[param_order.index(p)] for p in free]

    def objective(vec):
        params = dict(zip(free, vec))
        if alpha_fixed is not None:
            params["alpha"] = alpha_fixed
        nll, _ = walk_forward_nll(train_df, params, leagues)
        return nll

    print(f"[{tag}] fitting on train only ({len(free)} free params)...")
    t0 = time.time()
    res = minimize(objective, vec0, method="Nelder-Mead", bounds=b,
                    options={"maxfev": 220, "xatol": 1e-3, "fatol": 5.0, "adaptive": True})
    print(f"[{tag}] done in {time.time()-t0:.0f}s, train NLL={res.fun:.1f}")
    best = dict(zip(free, res.x))
    if alpha_fixed is not None:
        best["alpha"] = alpha_fixed
    return best


v1_train_params = fit_v1_train_only(tag="v1")
alpha08_train_params = fit_v1_train_only(alpha_fixed=0.8, tag="alpha=0.8")

with open("stage4_v1_train_params.json", "w") as f:
    json.dump(v1_train_params, f, indent=2)
with open("stage4_alpha08_train_params.json", "w") as f:
    json.dump(alpha08_train_params, f, indent=2)


# ---------------------------------------------------------------------------
# 2) Continue walk-forward over the FULL dataset with train-fit hyperparams
#    frozen, collect predictions for TEST matches only.
# ---------------------------------------------------------------------------
def neg_wll_rho(rho, gh, ga, lam, mu, w=None):
    if w is None:
        w = np.ones(len(gh))
    ll = 0.0
    for i in range(len(gh)):
        x, y = int(gh[i]), int(ga[i])
        if x <= 1 and y <= 1:
            t = _tau(x, y, lam[i], mu[i], rho)
            if t <= 0:
                return 1e12
            ll += w[i] * np.log(t)
    return -ll


def evaluate_pi_rating(params, tag):
    model = PiRatingDixonColesModel(
        home_adv=params["home_adv"], scale=params["scale"], alpha=params["alpha"],
        lr_attack=params["lr_attack"], lr_defence=params["lr_defence"],
        league_intercepts={lg: params[f"c_{lg}"] for lg in leagues},
    )
    test_rows, train_rows = [], []
    for row in df.itertuples(index=False):
        lam_h, lam_a = model.update(row.league, row.home_team, row.away_team,
                                     row.home_goals, row.away_goals, row.home_npxG, row.away_npxG)
        rec = (row.league, row.date, row.home_team, row.away_team,
               row.home_goals, row.away_goals, lam_h, lam_a)
        if row.date >= CUTOFF:
            test_rows.append(rec)
        else:
            train_rows.append(rec)
    cols = ["league", "date", "home_team", "away_team", "gh", "ga", "lam", "mu"]
    test_out = pd.DataFrame(test_rows, columns=cols)
    train_out = pd.DataFrame(train_rows, columns=cols)

    # fit rho on TRAIN predictions only, apply (frozen) to test scoring
    rhos = np.linspace(-0.30, 0.10, 41)
    nlls = [neg_wll_rho(r, train_out.gh.to_numpy(), train_out.ga.to_numpy(),
                         train_out.lam.to_numpy(), train_out.mu.to_numpy()) for r in rhos]
    best_rho = float(rhos[int(np.argmin(nlls))])
    print(f"[{tag}] train-fit rho = {best_rho:.4f}")

    test_out.to_csv(f"stage4_{tag}_test_predictions.csv", index=False)
    with open(f"stage4_{tag}_rho.json", "w") as f:
        json.dump({"rho": best_rho}, f)
    print(f"[{tag}] collected {len(test_out)} test predictions")
    return test_out, best_rho


pred_v1, rho_v1 = evaluate_pi_rating(v1_train_params, "v1")
pred_alpha08, rho_alpha08 = evaluate_pi_rating(alpha08_train_params, "alpha08")

print("\nDone with pi-rating out-of-sample predictions.")
