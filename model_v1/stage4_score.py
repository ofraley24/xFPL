"""
Stage 4: score every out-of-sample prediction set (v1 pi-rating, alpha=0.8
pi-rating, weighted-MLE Dixon-Coles benchmark) on RPS, log-loss, and
calibration, over the same test-period matches.
"""
import json
import numpy as np
import pandas as pd
from scipy.stats import poisson

from dixon_coles_mle import _tau


def score_matrix(lam, mu, rho, max_goals=10):
    xs = np.arange(max_goals + 1)
    px = poisson.pmf(xs, lam)
    py = poisson.pmf(xs, mu)
    mat = np.outer(px, py)
    for x in (0, 1):
        for y in (0, 1):
            mat[x, y] *= _tau(x, y, lam, mu, rho)
    return mat / mat.sum()


def probs_1x2(lam, mu, rho):
    mat = score_matrix(lam, mu, rho)
    p_home = np.tril(mat, -1).sum()
    p_draw = np.trace(mat)
    p_away = np.triu(mat, 1).sum()
    return np.array([p_home, p_draw, p_away])


def rps(probs, outcome_idx):
    cum_p = np.cumsum(probs)
    cum_o = np.cumsum(np.eye(3)[outcome_idx])
    return np.sum((cum_p - cum_o) ** 2) / 2


def log_loss(probs, outcome_idx, eps=1e-12):
    return -np.log(max(probs[outcome_idx], eps))


def outcome_idx(gh, ga):
    if gh > ga:
        return 0
    if gh == ga:
        return 1
    return 2


def score_predictions(dfp: pd.DataFrame, rho, rho_col=None, label=""):
    rows = []
    for row in dfp.itertuples(index=False):
        r = getattr(row, rho_col) if rho_col else rho
        p = probs_1x2(row.lam, row.mu, r)
        oi = outcome_idx(row.gh, row.ga)
        rows.append({
            "league": row.league, "date": row.date,
            "home_team": row.home_team, "away_team": row.away_team,
            "p_home": p[0], "p_draw": p[1], "p_away": p[2],
            "outcome": oi, "rps": rps(p, oi), "log_loss": log_loss(p, oi),
        })
    out = pd.DataFrame(rows)
    print(f"\n=== {label} ===")
    print(f"  n = {len(out)}")
    print(f"  mean RPS      = {out['rps'].mean():.4f}")
    print(f"  mean log-loss = {out['log_loss'].mean():.4f}")
    return out


def calibration_table(scored: pd.DataFrame, label=""):
    scored = scored.copy()
    scored["home_win"] = (scored["outcome"] == 0).astype(int)
    scored["bucket"] = pd.qcut(scored["p_home"], 8, duplicates="drop")
    calib = scored.groupby("bucket", observed=True).agg(
        mean_pred=("p_home", "mean"), mean_actual=("home_win", "mean"), n=("home_win", "size"))
    print(f"\n--- {label}: calibration (predicted vs actual home-win rate) ---")
    print(calib)
    return calib


# ---------------------------------------------------------------------------
v1_pred = pd.read_csv("stage4_v1_test_predictions.csv", parse_dates=["date"])
with open("stage4_v1_rho.json") as f:
    rho_v1 = json.load(f)["rho"]

alpha08_pred = pd.read_csv("stage4_alpha08_test_predictions.csv", parse_dates=["date"])
with open("stage4_alpha08_rho.json") as f:
    rho_alpha08 = json.load(f)["rho"]

dc_pred = pd.read_csv("stage4_dc_mle_test_predictions.csv", parse_dates=["date"])

print(f"v1 train-fit rho = {rho_v1:.4f}, alpha=0.8 train-fit rho = {rho_alpha08:.4f}")

# Restrict everyone to the common set of matches (DC-MLE benchmark drops the
# first ~2 months of the test window before its first quarterly refit).
key_cols = ["league", "date", "home_team", "away_team"]
common = dc_pred[key_cols].drop_duplicates()
v1_pred_c = v1_pred.merge(common, on=key_cols, how="inner")
alpha08_pred_c = alpha08_pred.merge(common, on=key_cols, how="inner")

print(f"\nCommon test set size: {len(common)}  "
      f"(v1: {len(v1_pred_c)}, alpha08: {len(alpha08_pred_c)}, dc_mle: {len(dc_pred)})")

scored_v1 = score_predictions(v1_pred_c, rho_v1, label="v1 pi-rating (alpha=0.47, out-of-sample)")
scored_alpha08 = score_predictions(alpha08_pred_c, rho_alpha08, label="pi-rating, alpha pinned to 0.8 (out-of-sample)")
scored_dc = score_predictions(dc_pred, None, rho_col="rho", label="Weighted-MLE Dixon-Coles benchmark (out-of-sample)")

calibration_table(scored_v1, "v1 pi-rating")
calibration_table(scored_dc, "DC-MLE benchmark")

# Save everything for the writeup
scored_v1.to_csv("stage4_scored_v1.csv", index=False)
scored_alpha08.to_csv("stage4_scored_alpha08.csv", index=False)
scored_dc.to_csv("stage4_scored_dc.csv", index=False)

summary = {
    "n_common": len(common),
    "v1": {"rps": float(scored_v1.rps.mean()), "log_loss": float(scored_v1.log_loss.mean())},
    "alpha08": {"rps": float(scored_alpha08.rps.mean()), "log_loss": float(scored_alpha08.log_loss.mean())},
    "dc_mle": {"rps": float(scored_dc.rps.mean()), "log_loss": float(scored_dc.log_loss.mean())},
}
with open("stage4_summary.json", "w") as f:
    json.dump(summary, f, indent=2)
print("\n=== SUMMARY ===")
print(json.dumps(summary, indent=2))
