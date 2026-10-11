"""
Stage 4: weighted-MLE Dixon-Coles benchmark, refit quarterly per league
within the test period, scored on the same test matches as the pi-rating
models (see stage4_harness.py).
"""
import time
import numpy as np
import pandas as pd

from dixon_coles_mle import fit_dixon_coles_mle, dc_predict

CUTOFF = pd.Timestamp("2024-08-01")

df = pd.read_csv("matches_unified.csv", parse_dates=["date"]).sort_values("date").reset_index(drop=True)
leagues = sorted(df["league"].unique())
test_df = df[df["date"] >= CUTOFF].reset_index(drop=True)
test_end = test_df["date"].max()

refit_dates = pd.date_range(CUTOFF, test_end + pd.Timedelta(days=90), freq="QS")  # quarterly refit points
print(f"Refit points: {[d.date() for d in refit_dates]}")

rows = []
t0 = time.time()
for league in leagues:
    league_df = df[df.league == league].reset_index(drop=True)
    fits = {}
    for rd in refit_dates:
        fit = fit_dixon_coles_mle(league_df, rd)
        if fit is not None:
            fits[rd] = fit
    if not fits:
        print(f"  [{league}] no fits possible, skipping")
        continue
    fit_dates_sorted = sorted(fits.keys())

    league_test = test_df[test_df.league == league]
    for row in league_test.itertuples(index=False):
        # use the most recent refit strictly before this match's date
        applicable = [d for d in fit_dates_sorted if d <= row.date]
        if not applicable:
            continue
        fit = fits[applicable[-1]]
        lam, mu = dc_predict(fit, row.home_team, row.away_team)
        rows.append((league, row.date, row.home_team, row.away_team,
                     row.home_goals, row.away_goals, lam, mu, fit["rho"]))
    print(f"  [{league}] {len(fits)} refits done")

out = pd.DataFrame(rows, columns=["league", "date", "home_team", "away_team",
                                    "gh", "ga", "lam", "mu", "rho"])
out.to_csv("stage4_dc_mle_test_predictions.csv", index=False)
print(f"\nDone in {time.time()-t0:.1f}s. Collected {len(out)} DC-MLE test predictions.")
