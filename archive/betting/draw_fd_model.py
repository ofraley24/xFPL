"""
Draw model rebuilt on football-data.co.uk Pinnacle closing prices.

Five leagues (EPL, La Liga, Bundesliga, Serie A, Ligue 1), 2014-2025 matched to
Understat for the pi-rating lambdas.  Market anchor = Pinnacle CLOSING 1X2,
proportionally devigged.  Target 1[draw].  Every model carries the market draw
logit as a fixed offset.  Walk-forward by season, test seasons 2018-2025.

Feature groups (fixed in advance):
  A  recalibration of the market draw logit
  B  A + market supremacy, |supremacy|, lambda total, sup x total, total^2, league dummies
  C  B + rest days (domestic), season progress, midweek flag, kick-off hour
  D  C + walk-forward team draw propensity
  E  D + market microstructure: Pinnacle open->close draw drift, Pinnacle-vs-average-book draw gap
  GB boosted depth-2 trees on E's features with the market logit as offset
  T  (2019+ only) B + the Pinnacle closing over/under 2.5 price, as a totals feature
Null control: labels shuffled within deciles of the market draw probability.
"""
import numpy as np, pandas as pd, sys, warnings
from scipy.optimize import minimize
from sklearn.tree import DecisionTreeRegressor
warnings.filterwarnings("ignore")
rng = np.random.default_rng(21)

j = pd.read_pickle("fd_matched.pkl")
j["date"] = pd.to_datetime(j.date)
pred = pd.read_csv("/home/claude/draw/club_state_predictions.csv")[["match_id", "pH_M0rho", "pD_M0rho", "pA_M0rho"]]
j = j.merge(pred, on="match_id", how="left")


def devig(h, d, a):
    q = np.column_stack([1 / h, 1 / d, 1 / a])
    return q / q.sum(1, keepdims=True), q.sum(1)

ok = j[["PSCH", "PSCD", "PSCA"]].notna().all(axis=1)
j = j[ok & j.pD_M0rho.notna()].copy()
P, ov = devig(j.PSCH.values, j.PSCD.values, j.PSCA.values)
j["mH"], j["mD"], j["mA"], j["ov"] = P[:, 0], P[:, 1], P[:, 2], ov
j = j[(j.ov > 0.97) & (j.ov < 1.10)].copy()
# Pinnacle opening, average-book closing
Po = np.full((len(j), 3), np.nan)
m_ = j[["PSH", "PSD", "PSA"]].notna().all(axis=1).values
Po[m_], _ = devig(j.PSH.values[m_], j.PSD.values[m_], j.PSA.values[m_])
j["oD"] = Po[:, 1]
Pa = np.full((len(j), 3), np.nan)
m_ = j[["AvgCH", "AvgCD", "AvgCA"]].notna().all(axis=1).values
Pa[m_], _ = devig(j.AvgCH.values[m_], j.AvgCD.values[m_], j.AvgCA.values[m_])
j["aD"] = Pa[:, 1]
# Pinnacle closing over/under 2.5 (fallback: average-book closing)
for a_, b_, nm in (("PC>2.5", "PC<2.5", "pin"), ("AvgC>2.5", "AvgC<2.5", "avg")):
    okk = j[[a_, b_]].notna().all(axis=1).values
    q = np.full(len(j), np.nan)
    q[okk] = (1 / j[a_].values[okk]) / (1 / j[a_].values[okk] + 1 / j[b_].values[okk])
    j["over_" + nm] = q
j["over"] = j.over_pin.fillna(j.over_avg)
j["season"] = j.season.astype(int)
j = j.sort_values(["date", "match_id"]).reset_index(drop=True)
print("matched with Pinnacle close:", len(j), " seasons", j.season.min(), "-", j.season.max())
print(j.groupby("league").size().to_dict())

# -------------------------------------------------- rest / propensity / progress (all six leagues' fixtures)
allm = pd.read_pickle("/home/claude/draw/matches.pkl")
allm = allm[allm.match_id.notna()].copy()
allm["match_id"] = allm.match_id.astype(int)
allm["date"] = pd.to_datetime(allm.date)
allm = allm.sort_values(["date", "match_id"]).reset_index(drop=True)
allm = allm.merge(pred[["match_id", "pD_M0rho"]], on="match_id", how="left")
allm["res"] = (allm.home_goals == allm.away_goals).astype(float) - allm.pD_M0rho
last, prop, rows, K = {}, {}, {}, 40.0
for r in allm.itertuples():
    f = []
    for team in (r.home_team, r.away_team):
        key = (r.league, team)
        rest = (r.date - last[key]).days if key in last else 14
        s, n = prop.get(key, (0.0, 0.0))
        f += [min(rest, 14), s / (n + K)]
    rows[r.match_id] = f
    for team in (r.home_team, r.away_team):
        key = (r.league, team)
        last[key] = r.date
        s, n = prop.get(key, (0.0, 0.0))
        prop[key] = (s * 0.98 + (0 if pd.isna(r.res) else r.res), n * 0.98 + 1)
F = pd.DataFrame.from_dict(rows, orient="index", columns=["rest_h", "prop_h", "rest_a", "prop_a"])
g = allm.groupby(["league", "season"]).date
allm["prog"] = (allm.date - g.transform("min")).dt.days / (g.transform("max") - g.transform("min")).dt.days
j = j.merge(F, left_on="match_id", right_index=True, how="left").merge(allm[["match_id", "prog"]], on="match_id", how="left")


def lg(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))

off = lg(j.mD.values)
sup = np.log(j.mH.values / j.mA.values)
tot = (j.lam_h + j.lam_a).values
hr = pd.to_datetime(j.date).dt.hour.values
dow = pd.to_datetime(j.date).dt.dayofweek.values
X = pd.DataFrame({
    "slope": off, "sup": sup, "abs_sup": np.abs(sup), "tot": tot, "sup_x_tot": np.abs(sup) * tot, "tot2": tot ** 2,
    **{f"L_{l}": (j.league == l).astype(float).values for l in ("Bundesliga", "La_liga", "Ligue_1", "Serie_A")},
    "rest_min": np.minimum(j.rest_h, j.rest_a).values, "rest_diff": (j.rest_h - j.rest_a).values,
    "short_both": ((j.rest_h <= 4) & (j.rest_a <= 4)).astype(float).values,
    "prog": j.prog.values, "prog2": j.prog.values ** 2,
    "midweek": np.isin(dow, [1, 2, 3]).astype(float), "hour": hr.astype(float),
    "prop_sum": (j.prop_h + j.prop_a).values, "prop_h": j.prop_h.values, "prop_a": j.prop_a.values,
    "drift": (lg(j.mD.values) - lg(j.oD.values)),
    "book_gap": (lg(j.mD.values) - lg(j.aD.values)),
    "over_mkt": lg(j.over.values),
})
X["drift"] = X.drift.fillna(0.0); X["book_gap"] = X.book_gap.fillna(0.0)
Bc = ["slope", "sup", "abs_sup", "tot", "sup_x_tot", "tot2", "L_Bundesliga", "L_La_liga", "L_Ligue_1", "L_Serie_A"]
Cc = Bc + ["rest_min", "rest_diff", "short_both", "prog", "prog2", "midweek", "hour"]
Dc = Cc + ["prop_sum", "prop_h", "prop_a"]
Ec = Dc + ["drift", "book_gap"]
GROUPS = {"A": ["slope"], "B": Bc, "C": Cc, "D": Dc, "E": Ec}
y0 = (j.y.values == 1).astype(float) if "y" in j else (j.home_goals.values == j.away_goals.values).astype(float)
yy = np.where(j.home_goals > j.away_goals, 0, np.where(j.home_goals == j.away_goals, 1, 2))
y0 = (yy == 1).astype(float)
seasons = j.season.values
TEST = list(range(2018, 2026))


def fit_logit_offset(Xtr, ytr, otr, lam=1.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Z = np.column_stack([np.ones(len(Xtr)), (Xtr - mu) / sd])
    def f(b):
        z = otr + Z @ b
        p = 1 / (1 + np.exp(-z))
        return (np.logaddexp(0, z) - ytr * z).sum() + 0.5 * lam * (b[1:] ** 2).sum(), Z.T @ (p - ytr) + lam * np.r_[0, b[1:]]
    b = minimize(f, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B").x
    return lambda Xte, ote: 1 / (1 + np.exp(-(ote + np.column_stack([np.ones(len(Xte)), (Xte - mu) / sd]) @ b)))


def fit_boost(Xtr, ytr, otr, Xva, yva, ova, rounds=300, lr=0.04, depth=2, leaf=200):
    Ftr, Fva = otr.copy(), ova.copy()
    trees, best, best_ll, since = [], 0, 1e9, 0
    for m in range(rounds):
        p = 1 / (1 + np.exp(-Ftr))
        g_, h_ = ytr - p, np.clip(p * (1 - p), 1e-6, None)
        t = DecisionTreeRegressor(max_depth=depth, min_samples_leaf=leaf).fit(Xtr, g_ / h_, sample_weight=h_)
        Ftr = Ftr + lr * t.predict(Xtr); Fva = Fva + lr * t.predict(Xva); trees.append(t)
        pv = 1 / (1 + np.exp(-Fva))
        l = -(yva * np.log(pv) + (1 - yva) * np.log(1 - pv)).mean()
        if l < best_ll - 1e-6: best_ll, best, since = l, m + 1, 0
        else:
            since += 1
            if since >= 25: break
    trees = trees[:max(best, 1)]
    return lambda Xte, ote: 1 / (1 + np.exp(-(ote + lr * sum(t.predict(Xte) for t in trees)))), best


def run(y, tot_mask=None, boost=True):
    out = {k: np.full(len(y), np.nan) for k in ["market", *GROUPS, "GB", "T", "Tbase"]}
    nr = []
    for s in TEST:
        te, tr = seasons == s, seasons < s
        out["market"][te] = 1 / (1 + np.exp(-off[te]))
        for gname, cols in GROUPS.items():
            Xa = X[cols].values
            out[gname][te] = fit_logit_offset(Xa[tr], y[tr], off[tr])(Xa[te], off[te])
        if boost:
            Xa = X[Ec[1:]].values
            va, tr2 = tr & (seasons == s - 1), tr & (seasons < s - 1)
            _, nb = fit_boost(Xa[tr2], y[tr2], off[tr2], Xa[va], y[va], off[va])
            pr, _ = fit_boost(Xa[tr], y[tr], off[tr], Xa[va], y[va], off[va], rounds=max(nb, 1))
            out["GB"][te] = pr(Xa[te], off[te]); nr.append(nb)
        # totals market subsample (needs over/under price in train and test rows)
        have = X.over_mkt.notna().values
        if have[te].any() and (tr & have).sum() > 3000:
            for key, cols in (("Tbase", Bc), ("T", Bc + ["over_mkt"])):
                Xa = X[cols].values
                m_tr, m_te = tr & have, te & have
                out[key][m_te] = fit_logit_offset(Xa[m_tr], y[m_tr], off[m_tr])(Xa[m_te], off[m_te])
    return out, nr


def ll(p, y):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))

if __name__ == "__main__":
    NP = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    # ------------------------------------------------ 1) model vs Pinnacle close
    Y = np.eye(3)[yy]
    def sc(Pm):
        p = np.clip(Pm, 1e-9, 1)
        l = -np.log(p[np.arange(len(p)), yy])
        rps = ((np.cumsum(p, 1)[:, :2] - np.cumsum(Y, 1)[:, :2]) ** 2).sum(1) / 2
        return l, rps, ll(p[:, 1], y0)
    PM = j[["pH_M0rho", "pD_M0rho", "pA_M0rho"]].values
    PK = j[["mH", "mD", "mA"]].values
    t_ = seasons >= 2018
    print(f"\n=== Model (Dixon-Coles) vs Pinnacle closing, seasons 2018-2025, n={t_.sum()}, draw rate {y0[t_].mean():.4f}")
    sm, sk = sc(PM), sc(PK)
    for n, v in (("model", sm), ("Pinnacle close", sk)):
        print(f"{n:16s} 1X2 ll {v[0][t_].mean():.5f}  RPS {v[1][t_].mean():.5f}  draw ll {v[2][t_].mean():.5f}  mean P(D) {(PM if n=='model' else PK)[t_,1].mean():.4f}")
    for nm, i in (("1X2 ll", 0), ("RPS", 1), ("draw ll", 2)):
        d = (sm[i] - sk[i])[t_]
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(1500)])
        print(f"  gap {nm:8s} {d.mean():+.5f} [{np.percentile(bs,2.5):+.5f}, {np.percentile(bs,97.5):+.5f}]")
    print("  draw ll gap by league:", {l: round(float((sm[2]-sk[2])[t_ & (j.league.values==l)].mean()), 5) for l in j.league.unique()})

    # ------------------------------------------------ 2) offset models
    res, nr = run(y0)
    test = seasons >= 2018
    print("\nboosting rounds by season:", nr)
    print(f"\nOffset models vs Pinnacle close, test 2018-2025: n={test.sum()}")
    base = ll(res["market"][test], y0[test])
    print(f"{'model':8s}{'draw ll':>10s}{'vs market':>11s}   95% CI")
    for k in ["market", "A", "B", "C", "D", "E", "GB"]:
        d = ll(res[k][test], y0[test]) - base
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(1500)])
        print(f"{k:8s}{ll(res[k][test], y0[test]).mean():10.5f}{d.mean():+11.5f}   [{np.percentile(bs,2.5):+.5f}, {np.percentile(bs,97.5):+.5f}]")
    print("\nBy test season, vs market (negative = better):")
    for k in ["A", "B", "C", "D", "E", "GB"]:
        print(f"  {k:3s}", " ".join(f"{(ll(res[k][seasons==s], y0[seasons==s]) - ll(res['market'][seasons==s], y0[seasons==s])).mean():+.5f}" for s in TEST))
    th = test & ~np.isnan(res["T"])
    if th.any():
        bT = ll(res["market"][th], y0[th])
        print(f"\nTotals market subsample (Pinnacle O/U 2.5 available): n={th.sum()}")
        for k in ("Tbase", "T"):
            d = ll(res[k][th], y0[th]) - bT
            bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(1500)])
            print(f"  {k:6s} B{'' if k=='Tbase' else ' + over/under'}: {d.mean():+.5f}  [{np.percentile(bs,2.5):+.5f}, {np.percentile(bs,97.5):+.5f}]")

    # ------------------------------------------------ 3) single features, with nulls
    print("\nEach feature added alone to the recalibrated market (walk-forward); 25 label shuffles")
    dec = pd.qcut(off, 10, labels=False)
    singles = ["sup", "abs_sup", "tot", "sup_x_tot", "tot2", "rest_min", "rest_diff", "short_both", "prog", "midweek",
               "hour", "prop_sum", "drift", "book_gap", "over_mkt"]
    def run_single(y, f):
        p = np.full(len(y), np.nan)
        for s in TEST:
            te, tr = seasons == s, seasons < s
            Xa = X[["slope", f]].values
            if f == "over_mkt":
                have = X.over_mkt.notna().values; te, tr = te & have, tr & have
                if tr.sum() < 3000 or not te.any(): continue
            p[te] = fit_logit_offset(Xa[tr], y[tr], off[tr])(Xa[te], off[te])
        return p
    print(f"{'feature':11s}{'real':>10s}{'null mean':>11s}{'null 5th':>10s}   n")
    for f in singles:
        pr = run_single(y0, f); m_ = test & ~np.isnan(pr)
        base_f = ll(1 / (1 + np.exp(-off[m_])), y0[m_]).mean()
        real = ll(pr[m_], y0[m_]).mean() - base_f
        nv = []
        for i in range(25):
            ys = y0.copy()
            for d_ in range(10):
                idx = np.where(dec == d_)[0]; ys[idx] = rng.permutation(y0[idx])
            ps = run_single(ys, f); mm = test & ~np.isnan(ps)
            nv.append(ll(ps[mm], ys[mm]).mean() - ll(1 / (1 + np.exp(-off[mm])), ys[mm]).mean())
        print(f"{f:11s}{real:+10.5f}{np.mean(nv):+11.5f}{np.percentile(nv,5):+10.5f}   {m_.sum()}")

    # ------------------------------------------------ 4) full-pipeline null
    print(f"\nFull-pipeline null ({NP} shuffles)")
    nulls = {k: [] for k in ["A", "B", "C", "D", "E", "GB"]}
    for i in range(NP):
        ys = y0.copy()
        for d_ in range(10):
            idx = np.where(dec == d_)[0]; ys[idx] = rng.permutation(y0[idx])
        r, _ = run(ys)
        b = ll(r["market"][test], ys[test]).mean()
        for k in nulls: nulls[k].append(ll(r[k][test], ys[test]).mean() - b)
    print(f"{'model':6s}{'real':>10s}{'null mean':>11s}{'null 5th pct':>14s}")
    for k in nulls:
        real = (ll(res[k][test], y0[test]) - base).mean(); nv = np.array(nulls[k])
        print(f"{k:6s}{real:+10.5f}{nv.mean():+11.5f}{np.percentile(nv,5):+14.5f}")
    pd.DataFrame({k: v for k, v in res.items()}).assign(match_id=j.match_id.values, season=seasons, y=y0, league=j.league.values).to_csv("draw_fd_predictions.csv", index=False)
