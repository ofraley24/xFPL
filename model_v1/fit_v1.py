import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from pi_rating_model import PiRatingDixonColesModel, walk_forward_nll, psi

df = pd.read_csv("matches_unified.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
leagues = sorted(df["league"].unique())
print("Leagues:", leagues, " total matches:", len(df))

# Sensible starting values -------------------------------------------------
league_log_means = {
    lg: float(np.log(df.loc[df.league == lg, ["home_goals", "away_goals"]].mean().mean()))
    for lg in leagues
}
print("Initial league log-mean goal rates:", league_log_means)

x0 = {
    "home_adv": 0.25,
    "scale": 3.0,
    "alpha": 0.6,   # literature expects heavy xG weight
    "lr_attack": 0.06,
    "lr_defence": 0.06,
}
for lg in leagues:
    x0[f"c_{lg}"] = league_log_means[lg] - 0.15  # subtract ~half home_adv, rough

param_order = ["home_adv", "scale", "alpha", "lr_attack", "lr_defence"] + [f"c_{lg}" for lg in leagues]

# quick timing check on a single pass
t0 = time.time()
nll0, _ = walk_forward_nll(df, x0, leagues)
t1 = time.time()
print(f"one pass = {t1 - t0:.2f}s, NLL={nll0:.1f}")

# ---------------------------------------------------------------------------
# Fit (Stage 1/2 hyperparameters) via a bounded Nelder-Mead on the in-sample
# walk-forward Poisson NLL. This is a sanity-check fit, not a proper
# rolling-origin CV (that's Stage 4) -- capped iteration budget so it runs
# in a few minutes.
# ---------------------------------------------------------------------------
vec0 = np.array([x0[p] for p in param_order])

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
    else:  # league intercepts
        bounds.append((-2.0, 2.0))


def objective(vec):
    params = dict(zip(param_order, vec))
    nll, _ = walk_forward_nll(df, params, leagues)
    return nll


eval_count = [0]


def callback(vec):
    eval_count[0] += 1
    if eval_count[0] % 10 == 0:
        print(f"  iter {eval_count[0]}: nll={objective(vec):.1f}")


print("\nFitting Stage 1/2 hyperparameters (Nelder-Mead, capped budget)...")
t0 = time.time()
res = minimize(
    objective, vec0, method="Nelder-Mead", bounds=bounds,
    options={"maxfev": 250, "xatol": 1e-3, "fatol": 5.0, "adaptive": True},
    callback=callback,
)
t1 = time.time()
print(f"Done in {t1 - t0:.1f}s, success={res.success}, nfev={res.nfev}")
print(f"Initial NLL={nll0:.1f}  Fitted NLL={res.fun:.1f}")

best_params = dict(zip(param_order, res.x))
print("\nFitted parameters:")
for k, v in best_params.items():
    print(f"  {k}: {v:.4f}")

import json
with open("fitted_params_stage1.json", "w") as f:
    json.dump(best_params, f, indent=2)
print("\nWrote fitted_params_stage1.json")
