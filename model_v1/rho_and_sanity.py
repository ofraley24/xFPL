import json
import numpy as np
import pandas as pd
from scipy.stats import poisson

from pi_rating_model import PiRatingDixonColesModel

df = pd.read_csv("matches_unified.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
leagues = sorted(df["league"].unique())

with open("fitted_params_stage1.json") as f:
    params = json.load(f)

model = PiRatingDixonColesModel(
    home_adv=params["home_adv"],
    scale=params["scale"],
    alpha=params["alpha"],
    lr_attack=params["lr_attack"],
    lr_defence=params["lr_defence"],
    league_intercepts={lg: params[f"c_{lg}"] for lg in leagues},
)

records = []
for row in df.itertuples(index=False):
    lam_h, lam_a = model.update(
        row.league, row.home_team, row.away_team,
        row.home_goals, row.away_goals, row.home_npxG, row.away_npxG,
    )
    records.append((row.league, row.date, row.home_team, row.away_team,
                     row.home_goals, row.away_goals, lam_h, lam_a))

hist = pd.DataFrame(records, columns=[
    "league", "date", "home_team", "away_team", "gh", "ga", "lam", "mu"
])
hist.to_csv("walk_forward_predictions.csv", index=False)
print(f"Collected {len(hist)} walk-forward (lambda, mu) predictions.")

# ---------------------------------------------------------------------------
# Fit rho (Dixon-Coles low-score dependence parameter) by MLE, using the
# frozen lambda/mu trajectory above (standard two-step approach).
# ---------------------------------------------------------------------------

def tau(x, y, lam, mu, rho):
    if x == 0 and y == 0:
        return 1 - lam * mu * rho
    if x == 0 and y == 1:
        return 1 + lam * rho
    if x == 1 and y == 0:
        return 1 + mu * rho
    if x == 1 and y == 1:
        return 1 - rho
    return 1.0


def neg_ll_rho(rho, hist):
    ll = 0.0
    for row in hist.itertuples(index=False):
        t = tau(row.gh, row.ga, row.lam, row.mu, rho)
        if t <= 0:
            return 1e12
        ll += np.log(t)
    return -ll


rhos = np.linspace(-0.30, 0.10, 81)
nlls = [neg_ll_rho(r, hist) for r in rhos]
best_rho = rhos[int(np.argmin(nlls))]
print(f"\nGrid-searched rho: {best_rho:.4f} (literature default: -0.13)")

model.rho = best_rho
params["rho"] = float(best_rho)
with open("fitted_params_v1.json", "w") as f:
    json.dump(params, f, indent=2)
print("Wrote fitted_params_v1.json (Stage 1 + Stage 2 hyperparameters, incl. rho)")

# ---------------------------------------------------------------------------
# Sanity check 1: predicted vs empirical low-score frequencies
# (this is the check the literature review explicitly asks for after adding
# the Dixon-Coles correction).
# ---------------------------------------------------------------------------
print("\n--- Predicted vs empirical low-score frequencies (with fitted rho) ---")
cells = [(0, 0), (1, 1), (1, 0), (0, 1)]
n = len(hist)
for x, y in cells:
    empirical = ((hist.gh == x) & (hist.ga == y)).mean()
    # average model-implied probability of this cell across all matches
    ps = []
    for row in hist.itertuples(index=False):
        p_indep = poisson.pmf(x, row.lam) * poisson.pmf(y, row.mu)
        p_dc = p_indep * tau(x, y, row.lam, row.mu, best_rho)
        ps.append(p_dc)
    predicted = np.mean(ps)
    # also show what independent Poisson (no DC correction) would have said
    ps_indep = [poisson.pmf(x, r.lam) * poisson.pmf(y, r.mu) for r in hist.itertuples(index=False)]
    predicted_indep = np.mean(ps_indep)
    print(f"  {x}-{y}: empirical={empirical:.4f}  DC-predicted={predicted:.4f}  "
          f"independent-Poisson={predicted_indep:.4f}")

# ---------------------------------------------------------------------------
# Sanity check 2: rating trajectories for a handful of well-known teams
# ---------------------------------------------------------------------------
print("\n--- Final attack/defence ratings, selected teams ---")
watch = {
    "EPL": ["Manchester City", "Liverpool", "Manchester United", "Burnley"],
    "La_liga": ["Real Madrid", "Barcelona"],
    "Bundesliga": ["Bayern Munich"],
    "Serie_A": ["Juventus", "Napoli"],
}
for lg, teams in watch.items():
    st = model.ratings.get(lg)
    if st is None:
        continue
    for t in teams:
        if t in st.attack:
            print(f"  [{lg}] {t}: attack={st.attack[t]:+.3f}  defence={st.defence[t]:+.3f}")
        else:
            print(f"  [{lg}] {t}: not found (check spelling)")

# ---------------------------------------------------------------------------
# Sanity check 3: 1X2 calibration bucket check (very coarse, in-sample)
# ---------------------------------------------------------------------------
print("\n--- Coarse 1X2 calibration (in-sample, deciles of predicted home-win prob) ---")
probs = []
for row in hist.itertuples(index=False):
    p_home = 0.0
    p_draw = 0.0
    for x in range(10):
        for y in range(10):
            p_indep = poisson.pmf(x, row.lam) * poisson.pmf(y, row.mu)
            p = p_indep * tau(x, y, row.lam, row.mu, best_rho)
            if x > y:
                p_home += p
            elif x == y:
                p_draw += p
    probs.append(p_home)
hist["p_home"] = probs
hist["home_win"] = (hist.gh > hist.ga).astype(int)
hist["bucket"] = pd.qcut(hist["p_home"], 10, duplicates="drop")
calib = hist.groupby("bucket").agg(mean_pred=("p_home", "mean"), mean_actual=("home_win", "mean"), n=("home_win", "size"))
print(calib)
