"""
Does anything predict the draw beyond the Betfair T-45 draw price?

Target: 1[draw].  Every model is anchored on the market: the T-45 devigged
draw probability enters as a fixed offset (logit), so a model can only win by
learning where the market is wrong.  Walk-forward by season (train on all
earlier seasons, test on the next), test seasons 2020-2025.

Pre-specified feature groups:
  A  recalibration of the market draw logit (slope + intercept)
  B  A + market supremacy logit(pH/(pH+pA)), |supremacy|, total goals (lambda
     sum), supremacy x total, total^2, league dummies
  C  B + rest days (domestic fixtures only), season progress
  D  C + walk-forward team draw propensity (shrunk, vs model expectation)
  GB boosted trees (depth 2) on D's features, offset = market logit
Null control: shuffle the draw labels within deciles of the market draw
probability and rerun the entire pipeline, to see what "improvement over the
market" pure noise produces.
"""
import numpy as np, pandas as pd, sys
from scipy.optimize import minimize
from sklearn.tree import DecisionTreeRegressor

rng = np.random.default_rng(3)
j = pd.read_pickle("bf_eval_final.pkl")
j["date"] = pd.to_datetime(j.date)
j = j.sort_values(["date", "match_id"]).reset_index(drop=True)
j["season"] = j.season.astype(int)

# ------------------------------------------------------------ extra features
allm = pd.read_pickle("matches.pkl")
allm = allm[allm.match_id.notna()].copy()
allm["date"] = pd.to_datetime(allm.date)
allm = allm.sort_values(["date", "match_id"]).reset_index(drop=True)
pred = pd.read_csv("club_state_predictions.csv")[["match_id", "pD_M0rho"]]
allm["match_id"] = allm.match_id.astype(int)
allm = allm.merge(pred, on="match_id", how="left")
allm["draw"] = (allm.home_goals == allm.away_goals).astype(float)
allm["res"] = allm.draw - allm.pD_M0rho

last = {}
prop = {}
K = 40.0
rows = {}
for r in allm.itertuples():
    feats = []
    for team in (r.home_team, r.away_team):
        key = (r.league, team)
        rest = (r.date - last[key]).days if key in last else 14
        s, n = prop.get(key, (0.0, 0.0))
        feats += [min(rest, 14), s / (n + K)]
    rows[r.match_id] = feats
    for team in (r.home_team, r.away_team):
        key = (r.league, team)
        last[key] = r.date
        s, n = prop.get(key, (0.0, 0.0))
        prop[key] = (s * 0.98 + r.res, n * 0.98 + 1)
F = pd.DataFrame.from_dict(rows, orient="index",
                           columns=["rest_h", "prop_h", "rest_a", "prop_a"])
j = j.merge(F, left_on="match_id", right_index=True, how="left")

# season progress within league-season
g = allm.groupby(["league", "season"]).date
allm["prog"] = (allm.date - g.transform("min")).dt.days / (g.transform("max") - g.transform("min")).dt.days
j = j.merge(allm[["match_id", "prog"]], on="match_id", how="left")

# ------------------------------------------------------------ design matrices
def lg(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))

off = lg(j.mD_t45.values)
sup = np.log(j.mH_t45.values / j.mA_t45.values)
tot = (j.lam_h + j.lam_a).values
X = pd.DataFrame({
    "slope": off,
    "sup": sup, "abs_sup": np.abs(sup), "tot": tot, "sup_x_tot": np.abs(sup) * tot, "tot2": tot ** 2,
    "L_bl": (j.league == "Bundesliga").astype(float).values, "L_ll": (j.league == "La_liga").astype(float).values,
    "rest_min": np.minimum(j.rest_h, j.rest_a).values, "rest_diff": (j.rest_h - j.rest_a).values,
    "short_both": ((j.rest_h <= 4) & (j.rest_a <= 4)).astype(float).values,
    "prog": j.prog.values, "prog2": j.prog.values ** 2,
    "prop_sum": (j.prop_h + j.prop_a).values, "prop_h": j.prop_h.values, "prop_a": j.prop_a.values,
})
GROUPS = {
    "A": ["slope"],
    "B": ["slope", "sup", "abs_sup", "tot", "sup_x_tot", "tot2", "L_bl", "L_ll"],
    "C": ["slope", "sup", "abs_sup", "tot", "sup_x_tot", "tot2", "L_bl", "L_ll",
          "rest_min", "rest_diff", "short_both", "prog", "prog2"],
    "D": ["slope", "sup", "abs_sup", "tot", "sup_x_tot", "tot2", "L_bl", "L_ll",
          "rest_min", "rest_diff", "short_both", "prog", "prog2", "prop_sum", "prop_h", "prop_a"],
}
y0 = (j.y.values == 1).astype(float)
seasons = j.season.values


def fit_logit_offset(Xtr, ytr, otr, lam=1.0):
    """logistic with fixed offset; the 'slope' column is a deviation from 1
    (coefficient on offset beyond the 1.0 already in the offset)."""
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Z = np.column_stack([np.ones(len(Xtr)), (Xtr - mu) / sd])

    def f(b):
        z = otr + Z @ b
        p = 1 / (1 + np.exp(-z))
        ll = np.logaddexp(0, z) - ytr * z
        return ll.sum() + 0.5 * lam * (b[1:] ** 2).sum(), Z.T @ (p - ytr) + lam * np.r_[0, b[1:]]

    b = minimize(f, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B").x
    return lambda Xte, ote: 1 / (1 + np.exp(-(ote + np.column_stack([np.ones(len(Xte)), (Xte - mu) / sd]) @ b)))


def fit_boost(Xtr, ytr, otr, Xva, yva, ova, rounds=300, lr=0.04, depth=2, leaf=150):
    """Newton-boosted trees on the logit scale, starting from the offset."""
    Ftr, Fva = otr.copy(), ova.copy()
    trees, best, best_ll, sincebest = [], 0, 1e9, 0
    for m in range(rounds):
        p = 1 / (1 + np.exp(-Ftr))
        g, h = ytr - p, np.clip(p * (1 - p), 1e-6, None)
        t = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf).fit(Xtr, g / h, sample_weight=h)
        Ftr = Ftr + lr * t.predict(Xtr)
        Fva = Fva + lr * t.predict(Xva)
        trees.append(t)
        pv = 1 / (1 + np.exp(-Fva))
        ll = -(yva * np.log(pv) + (1 - yva) * np.log(1 - pv)).mean()
        if ll < best_ll - 1e-6:
            best_ll, best, sincebest = ll, m + 1, 0
        else:
            sincebest += 1
            if sincebest >= 25:
                break
    trees = trees[:max(best, 1)]
    return lambda Xte, ote: 1 / (1 + np.exp(-(ote + lr * sum(t.predict(Xte) for t in trees)))), best


def run(y, return_probs=False):
    """Walk-forward over test seasons; returns per-match probabilities per model."""
    out = {k: np.full(len(y), np.nan) for k in ["market", *GROUPS, "GB"]}
    nrounds = []
    for s in range(2020, 2026):
        te = seasons == s
        tr = seasons < s
        out["market"][te] = 1 / (1 + np.exp(-off[te]))
        for gname, cols in GROUPS.items():
            Xa = X[cols].values
            # 'slope' enters as a deviation from the fixed offset: use the offset column itself
            mdl = fit_logit_offset(Xa[tr], y[tr], off[tr])
            out[gname][te] = mdl(Xa[te], off[te])
        cols = GROUPS["D"][1:]
        Xa = X[cols].values
        va = tr & (seasons == s - 1)
        tr2 = tr & (seasons < s - 1)
        _, nb = fit_boost(Xa[tr2], y[tr2], off[tr2], Xa[va], y[va], off[va])
        # refit on all earlier seasons with the chosen number of rounds
        pr, _ = fit_boost(Xa[tr], y[tr], off[tr], Xa[va], y[va], off[va], rounds=nb if nb > 0 else 1)
        out["GB"][te] = pr(Xa[te], off[te])
        nrounds.append(nb)
    return out, nrounds


def ll(p, y):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


test = seasons >= 2020
res, nr = run(y0)
print("boosting rounds chosen by season 2020..2025:", nr)
print(f"\nTest 2020-2025: n={test.sum()}, draw rate {y0[test].mean():.4f}")
print(f"{'model':8s}{'draw logloss':>14s}{'vs market':>11s}{'95% CI (match bootstrap)':>28s}")
base = ll(res["market"][test], y0[test])
for k, p in res.items():
    d = ll(p[test], y0[test]) - base
    bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(2000)])
    print(f"{k:8s}{ll(p[test], y0[test]).mean():14.5f}{d.mean():+11.5f}   [{np.percentile(bs, 2.5):+.5f}, {np.percentile(bs, 97.5):+.5f}]")

# per-season stability of the improvement
print("\nImprovement vs market by test season (negative = better):")
for k in ["A", "B", "C", "D", "GB"]:
    row = []
    for s in range(2020, 2026):
        m = seasons == s
        row.append((ll(res[k][m], y0[m]) - ll(res["market"][m], y0[m])).mean())
    print(f"  {k:3s}", " ".join(f"{v:+.5f}" for v in row))

# ------------------------------------------------------------ null control
print("\nNull control: draw labels shuffled within deciles of the market draw probability")
dec = pd.qcut(off, 10, labels=False)
nulls = {k: [] for k in ["A", "B", "C", "D", "GB"]}
NP = int(sys.argv[1]) if len(sys.argv) > 1 else 20
for i in range(NP):
    ys = y0.copy()
    for d_ in range(10):
        idx = np.where(dec == d_)[0]
        ys[idx] = rng.permutation(y0[idx])
    r, _ = run(ys)
    b = ll(r["market"][test], ys[test]).mean()
    for k in nulls:
        nulls[k].append(ll(r[k][test], ys[test]).mean() - b)
print(f"{'model':6s}{'real':>10s}{'null mean':>11s}{'null 5th pct':>14s}{'real beats null':>17s}")
for k in nulls:
    real = (ll(res[k][test], y0[test]) - base).mean()
    nv = np.array(nulls[k])
    print(f"{k:6s}{real:+10.5f}{nv.mean():+11.5f}{np.percentile(nv, 5):+14.5f}{(real < nv).mean():17.0%}")
pd.DataFrame({k: v for k, v in res.items()}).assign(match_id=j.match_id, season=seasons, y=y0).to_csv("draw_offset_predictions.csv", index=False)

# ------------------------------------------------------------ single-feature additions
print("\nEach feature added alone to the recalibrated market (walk-forward), vs market; null = shuffled labels")
singles = ["sup", "abs_sup", "tot", "sup_x_tot", "tot2", "L_bl", "L_ll", "rest_min", "rest_diff",
           "short_both", "prog", "prop_sum", "prop_h", "prop_a"]
def run_single(y, f):
    p = np.full(len(y), np.nan)
    for s in range(2020, 2026):
        te, tr = seasons == s, seasons < s
        Xa = X[["slope", f]].values
        p[te] = fit_logit_offset(Xa[tr], y[tr], off[tr])(Xa[te], off[te])
    return p
base_ll = ll(1 / (1 + np.exp(-off[test])), y0[test]).mean()
print(f"{'feature':12s}{'real':>10s}{'null mean':>11s}{'null 5th pct':>14s}{'real beats null':>17s}")
for f in singles:
    real = ll(run_single(y0, f)[test], y0[test]).mean() - base_ll
    nv = []
    for i in range(30):
        ys = y0.copy()
        for d_ in range(10):
            idx = np.where(dec == d_)[0]
            ys[idx] = rng.permutation(y0[idx])
        nv.append(ll(run_single(ys, f)[test], ys[test]).mean() - ll(1 / (1 + np.exp(-off[test])), ys[test]).mean())
    nv = np.array(nv)
    print(f"{f:12s}{real:+10.5f}{nv.mean():+11.5f}{np.percentile(nv, 5):+14.5f}{(real < nv).mean():17.0%}")
