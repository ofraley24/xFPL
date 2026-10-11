"""Open search: does ANY combination of table-state / scrutiny / rival / scheduling
features predict the favourite's win or the draw beyond the Pinnacle close?

Walk-forward by season (train on all earlier Pinnacle-era seasons from 2014/15),
test seasons 2017/18-2025/26. Market logit is a fixed offset in every model.
Models: recalibration only; L2 logistic on all features; L2 logistic with a
pre-chosen set of pressure interactions; boosted trees (depth 2 and 3).
Null control: labels shuffled within deciles of the market probability.
Then a betting simulation for each model at the closing price.
"""
import numpy as np, pandas as pd, sys
from scipy.optimize import minimize
from sklearn.tree import DecisionTreeRegressor
from bottle_features import load

rng = np.random.default_rng(17)
c = load("close")
c = c[(c.season >= 2014) & (c.season <= 2025) & c.time_known & (c.ov_close < 1.1)].copy()
c = c.sort_values("ko").reset_index(drop=True)


def lg(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


num = ["fav_home", "fav_pos", "dog_pos", "fav_gap_lead", "dog_gap_lead", "fav_gap_top4", "dog_gap_top4",
       "fav_gap_rel", "dog_gap_rel", "fav_rem", "fav_ppg", "dog_ppg", "fav_rest", "dog_rest", "fav_form_vs_mkt",
       "dog_form_vs_mkt", "fav_rivals_won_since", "fav_rivals_dropped_since", "dog_rivals_won_since",
       "dog_rivals_dropped_since", "fav_title_race", "fav_top4_race", "dog_rel_fight", "fav_rel_fight",
       "dog_title_race", "dog_top4_race", "fav_dead", "dog_dead", "loc_hour", "concurrent", "plays_last_in_round",
       "prime_time", "super_sunday", "sunday", "fri_mon", "big_vs_big", "fav_last_fav_drop", "fav_last_lost",
       "fav_last_drew", "late", "fav_is_leader"]
for L in ("SP1", "D1", "I1", "F1"):
    c[f"L_{L}"] = (c.Div == L).astype(float)
num += ["L_SP1", "L_D1", "L_I1", "L_F1"]
# pre-chosen pressure interactions (the 'bottling' story, written down before fitting)
c["ix_title_late"] = c.fav_title_race * c.late
c["ix_title_rivalwon"] = c.fav_title_race * (c.fav_rivals_won_since > 0)
c["ix_title_rivaldrop"] = c.fav_title_race * (c.fav_rivals_dropped_since > 0)
c["ix_race_prime"] = c.fav_in_race * c.prime_time
c["ix_race_last"] = c.fav_in_race * c.plays_last_in_round.fillna(0)
c["ix_title_gapclose"] = c.fav_title_race * (np.abs(c.fav_gap_lead) <= 2)
c["ix_lastdrop_race"] = c.fav_in_race * c.fav_last_fav_drop
c["ix_dogrel_late"] = c.dog_rel_late
c["ix_dogdead"] = c.dog_dead
IX = ["ix_title_late", "ix_title_rivalwon", "ix_title_rivaldrop", "ix_race_prime", "ix_race_last",
      "ix_title_gapclose", "ix_lastdrop_race", "ix_dogrel_late", "ix_dogdead"]
X = c[num + IX].astype(float)
X = X.fillna(X.median())
seasons = c.season.values
TEST = list(range(2017, 2026))


def fit_logit_offset(Xtr, ytr, otr, lam=5.0):
    mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-9
    Z = np.column_stack([np.ones(len(Xtr)), (Xtr - mu) / sd])
    def f(b):
        z = otr + Z @ b
        p = 1 / (1 + np.exp(-z))
        return (np.logaddexp(0, z) - ytr * z).sum() + 0.5 * lam * (b[1:] ** 2).sum(), Z.T @ (p - ytr) + lam * np.r_[0, b[1:]]
    b = minimize(f, np.zeros(Z.shape[1]), jac=True, method="L-BFGS-B").x
    return lambda Xte, ote: 1 / (1 + np.exp(-(ote + np.column_stack([np.ones(len(Xte)), (Xte - mu) / sd]) @ b))), b


def fit_boost(Xtr, ytr, otr, Xva, yva, ova, rounds=400, lr=0.03, depth=2, leaf=250):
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
            if since >= 30: break
    trees = trees[:max(best, 1)]
    return lambda Xte, ote: 1 / (1 + np.exp(-(ote + lr * sum(t.predict(Xte) for t in trees)))), best


def ll(p, y):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


SETS = {"recal": [], "pressure_ix": IX, "all_logit": num + IX}


def run(y, off, boost=True):
    out = {k: np.full(len(y), np.nan) for k in ["market", *SETS, "gb2", "gb3"]}
    nr = []
    for s in TEST:
        te, tr = seasons == s, seasons < s
        out["market"][te] = 1 / (1 + np.exp(-off[te]))
        for k, cols in SETS.items():
            Xa = np.column_stack([off] + ([X[cols].values] if cols else []))  # first column: market logit (slope)
            out[k][te] = fit_logit_offset(Xa[tr], y[tr], off[tr])[0](Xa[te], off[te])
        if boost:
            Xa = np.column_stack([off, X.values])
            va, tr2 = tr & (seasons == s - 1), tr & (seasons < s - 1)
            for k, dep in (("gb2", 2), ("gb3", 3)):
                _, nb = fit_boost(Xa[tr2], y[tr2], off[tr2], Xa[va], y[va], off[va], depth=dep)
                pr, _ = fit_boost(Xa[tr], y[tr], off[tr], Xa[va], y[va], off[va], rounds=max(nb, 1), depth=dep)
                out[k][te] = pr(Xa[te], off[te]); nr.append((k, s, nb))
    return out, nr


test = seasons >= 2017
hold = seasons >= 2021
NP = int(sys.argv[1]) if len(sys.argv) > 1 else 10
results = {}
for target, pcol in (("fav_win", "p_fav"), ("draw", "p_draw")):
    y = c[target].values.astype(float)
    off = lg(c[pcol].values)
    res, nr = run(y, off)
    results[target] = res
    print(f"\n######## target: {target}  (test 2017/18-2025/26, n={test.sum()}, rate {y[test].mean():.4f})")
    print("boost rounds:", [x[2] for x in nr])
    base = ll(res["market"][test], y[test])
    print(f"{'model':12s}{'log loss':>10s}{'vs mkt':>10s}   95% CI            later half (2021+)")
    for k in res:
        d = ll(res[k][test], y[test]) - base
        bs = np.array([d[rng.integers(0, len(d), len(d))].mean() for _ in range(1500)])
        dh = (ll(res[k][hold], y[hold]) - ll(res["market"][hold], y[hold])).mean()
        print(f"{k:12s}{ll(res[k][test], y[test]).mean():10.5f}{d.mean():+10.5f}   [{np.percentile(bs,2.5):+.5f}, {np.percentile(bs,97.5):+.5f}]   {dh:+.5f}")
    # null
    dec = pd.qcut(off, 10, labels=False, duplicates="drop")
    nulls = {k: [] for k in res if k != "market"}
    for i in range(NP):
        ys = y.copy()
        for d_ in np.unique(dec):
            idx = np.where(dec == d_)[0]; ys[idx] = rng.permutation(y[idx])
        r, _ = run(ys, off)
        b = ll(r["market"][test], ys[test]).mean()
        for k in nulls: nulls[k].append(ll(r[k][test], ys[test]).mean() - b)
    print(f"null ({NP} shuffles):", {k: (round(np.mean(v), 5), round(np.percentile(v, 5), 5)) for k, v in nulls.items()})
    # coefficient view of the pressure-interaction model, fitted on everything before 2021
    tr = seasons < 2021
    Xa = np.column_stack([off, X[IX].values])
    _, b = fit_logit_offset(Xa[tr], y[tr], off[tr])
    print("pressure interactions, standardised coefs fitted on 2014-2020:", dict(zip(["intercept", "mkt_slope"] + IX, np.round(b, 3))))

# ------------------------------------------------ betting simulation at Pinnacle close
print("\n######## Betting at Pinnacle closing odds (no commission), test seasons 2017/18-2025/26")
for target, oddcol, label in (("fav_win", "odds_fav", "back favourite"), ("draw", "odds_D", "back draw")):
    y = c[target].values.astype(float)
    odds = c[oddcol].values
    for k in ("all_logit", "pressure_ix", "gb2", "gb3"):
        p = results[target][k]
        for thr in (0.0, 0.02, 0.05):
            sel = test & (p * odds - 1 > thr) & np.isfinite(odds)
            r = np.where(y[sel] == 1, odds[sel] - 1, -1.0)
            if len(r) < 30: print(f"  {label:15s} {k:12s} EV>{thr:.2f}: n={len(r)}"); continue
            bs = np.array([r[rng.integers(0, len(r), len(r))].mean() for _ in range(1000)])
            rh = np.where(y[sel & hold] == 1, odds[sel & hold] - 1, -1.0)
            print(f"  {label:15s} {k:12s} EV>{thr:.2f}: n={len(r):5d} ROI {r.mean()*100:+6.2f}% [{np.percentile(bs,2.5)*100:+.2f}, {np.percentile(bs,97.5)*100:+.2f}]  2021+: n={len(rh)} {rh.mean()*100 if len(rh) else np.nan:+.2f}%")
    # lay side (opposite) for the draw / favourite: bet against when model < market
    o = c[oddcol].values
    for k in ("all_logit", "gb2"):
        p = results[target][k]
        sel = test & (p * o - 1 < -0.05) & np.isfinite(o)
        r = np.where(y[sel] == 1, -(o[sel] - 1), 1.0)
        print(f"  lay {label[5:]:11s} {k:12s} EV<-0.05: n={len(r):5d} ROI per backer stake {r.mean()*100:+.2f}% (before exchange commission/spread)")
pd.DataFrame({f"{t}_{k}": v for t, r in results.items() for k, v in r.items()}).assign(
    season=seasons, Div=c.Div.values, HomeTeam=c.HomeTeam.values, AwayTeam=c.AwayTeam.values).to_csv("bottle_search_predictions.csv", index=False)
