import json
import time
import numpy as np
import pandas as pd
from scipy.optimize import minimize

from uncertainty_pi_rating_model import walk_forward_nll_uncertainty
from pi_rating_model import walk_forward_nll

df = pd.read_csv("matches_unified.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
leagues = sorted(df["league"].unique())

with open("fitted_params_v1.json") as f:
    v1_params = json.load(f)
with open("fitted_params_v1_uncertainty.json") as f:
    prev_unc = json.load(f)

nll_v1, _ = walk_forward_nll(df, v1_params, leagues)
print(f"v1 baseline NLL = {nll_v1:.1f}")

# ---------------------------------------------------------------------------
# Fix from last time: jointly refit lr_attack/lr_defence ALONGSIDE the
# uncertainty parameters, instead of holding them at v1's values (which were
# tuned assuming a constant 1x multiplier). This lets the base learning
# rates absorb whatever the "normal week" multiplier actually settles at,
# rather than the multiplier needing to hit some hand-derived reference of 1x.
# ---------------------------------------------------------------------------
free = ["lr_attack", "lr_defence", "q_day", "m_info", "sigma2_init"]
x0 = np.array([
    v1_params["lr_attack"], v1_params["lr_defence"],
    prev_unc["q_day"], prev_unc["m_info"], prev_unc["sigma2_init"],
])
bounds = [(0.001, 0.5), (0.001, 0.5), (1e-5, 2.0), (0.05, 20.0), (0.05, 20.0)]

def make_params(vec):
    p = dict(v1_params)
    p["lr_attack"], p["lr_defence"], p["q_day"], p["m_info"], p["sigma2_init"] = vec
    return p

def objective(vec):
    p = make_params(vec)
    nll, _ = walk_forward_nll_uncertainty(df, p, leagues)
    return nll

print("\nJoint refit: lr_attack, lr_defence, q_day, m_info, sigma2_init ...")
t0 = time.time()
res = minimize(objective, x0, method="Nelder-Mead", bounds=bounds,
                options={"maxfev": 200, "xatol": 1e-4, "fatol": 2.0, "adaptive": True})
print(f"Done in {time.time()-t0:.0f}s, nfev={res.nfev}")
print(f"v1 baseline NLL:              {nll_v1:.1f}")
print(f"Uncertainty-scaled (v2) NLL:  {res.fun:.1f}  (delta = {res.fun - nll_v1:+.1f})")

best = dict(zip(free, res.x))
print("\nFitted parameters:", best)

final_params = make_params(res.x)
with open("fitted_params_v1_uncertainty_v2.json", "w") as f:
    json.dump(final_params, f, indent=2)
print("Wrote fitted_params_v1_uncertainty_v2.json")

# ---------------------------------------------------------------------------
# Same gap-bucket breakdown as before, to check the fix worked (mult ~1x for
# normal weeks now) and that the close-season improvement survived.
# ---------------------------------------------------------------------------
_, model_v2, details = walk_forward_nll_uncertainty(df, final_params, leagues, return_details=True)

from pi_rating_model import PiRatingDixonColesModel
from scipy.stats import poisson as sp_poisson
m = PiRatingDixonColesModel(
    home_adv=v1_params["home_adv"], scale=v1_params["scale"], alpha=v1_params["alpha"],
    lr_attack=v1_params["lr_attack"], lr_defence=v1_params["lr_defence"],
    league_intercepts={lg: v1_params[f"c_{lg}"] for lg in leagues}, rho=v1_params.get("rho", -0.13),
)
last_seen = {}
rows = []
for row in df.itertuples(index=False):
    key_h = (row.league, row.home_team)
    key_a = (row.league, row.away_team)
    gap_h = (row.date - last_seen[key_h]).days if key_h in last_seen else np.nan
    gap_a = (row.date - last_seen[key_a]).days if key_a in last_seen else np.nan
    last_seen[key_h] = row.date
    last_seen[key_a] = row.date
    lam_h, lam_a = m.update(row.league, row.home_team, row.away_team,
                              row.home_goals, row.away_goals, row.home_npxG, row.away_npxG)
    step_nll = -sp_poisson.logpmf(row.home_goals, lam_h) - sp_poisson.logpmf(row.away_goals, lam_a)
    rows.append((row.league, row.date, row.home_team, row.away_team,
                 np.nanmax([gap_h, gap_a]), step_nll))

v1_details = pd.DataFrame(rows, columns=["league", "date", "home_team", "away_team", "gap_days", "nll_v1"])
merged = details.copy()
merged["gap_days"] = v1_details["gap_days"]
merged["nll_v1"] = v1_details["nll_v1"]
merged["nll_delta"] = merged["nll"] - merged["nll_v1"]

bins = [-1, 10, 20, 30, 45, 60, 400]
labels = ["<=10d", "11-20d", "21-30d", "31-45d", "46-60d", "60d+ (close season)"]
merged["gap_bucket"] = pd.cut(merged["gap_days"], bins=bins, labels=labels)

print("\n--- NLL delta by days-since-last-match bucket (negative = uncertainty model better) ---")
print(merged.groupby("gap_bucket", observed=True).agg(
    n=("nll_delta", "size"),
    mean_delta=("nll_delta", "mean"),
    total_delta=("nll_delta", "sum"),
    mean_mult=("mult_h", "mean"),
))
