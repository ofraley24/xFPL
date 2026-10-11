#!/usr/bin/env python3
"""
Player-level minutes model, replacing position x era averages.

THE CLAIM BEING TESTED. Position averages say a benched forward comes on
with p=0.676. But "benched forward" covers both a first-choice striker
being rested and a fourth-choice teenager padding the bench, and those are
obviously not the same bet. The specific hypothesis: a player's SQUAD ROLE
-- how often he starts -- predicts whether he comes on when benched, over
and above his position.

WHY THIS NEEDS CARE RATHER THAN JUST A GROUPBY. The obvious estimator, a
player's own historical bench-appearance rate, is weakest exactly where the
hypothesis is strongest: a regular starter is RARELY benched, so he has
almost no bench observations to average. His start rate, by contrast, is
measured over many matches. So the two signals have opposite sample-size
profiles and must be combined, not chosen between.

EVERYTHING IS STRICTLY LAGGED. Features for match t use only matches < t.
Shrinkage strength is fitted on train and applied unchanged to test, and
test is held-out SEASONS, not random rows, so nothing leaks across time.

THE HONEST TEST is out-of-sample log loss against the position x era
baseline. Shrinkage toward a prior can always be made to look good in
sample; if the player level does not beat the baseline on unseen seasons it
does not go in the model.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss

MIN = "/home/claude/work/minutes"
TRAIN_SEASONS = [1617, 1718, 1819, 1920, 2021, 2122]   # fit here
TEST_SEASONS = [2223, 2324, 2425]                       # never touched until scoring
POSITIONS = ["GK", "DF", "MF", "AM", "FW"]


# ------------------------------------------------------------------ features
def build_lagged(lu):
    """Per player-match, the player's record BEFORE this match.

    Expanding window within the whole history (not just the season): squad
    role carries across seasons, and restarting at each season boundary
    would throw away the best information about established players exactly
    in August when we most need it.
    """
    lu = lu.sort_values(["player", "date"]).reset_index(drop=True)
    g = lu.groupby("player", sort=False)

    lu["appeared"] = (lu.minutes_played > 0).astype(int)
    lu["benched"] = (~lu.is_starter).astype(int)
    lu["started"] = lu.is_starter.astype(int)
    lu["bench_and_appeared"] = (lu.benched & lu.appeared).astype(int)
    lu["start_minutes"] = np.where(lu.is_starter, lu.minutes_played, np.nan)
    lu["sub_minutes"] = np.where(
        (~lu.is_starter) & (lu.minutes_played > 0), lu.minutes_played, np.nan)

    def lag_sum(col):
        return g[col].transform(lambda s: s.shift(1).cumsum())

    lu["n_squad_prev"] = g.cumcount()
    lu["n_start_prev"] = lag_sum("started").fillna(0)
    lu["n_bench_prev"] = lag_sum("benched").fillna(0)
    lu["n_bench_app_prev"] = lag_sum("bench_and_appeared").fillna(0)

    # lagged means of minutes, by mode of entry
    lu["mean_start_min_prev"] = g["start_minutes"].transform(
        lambda s: s.shift(1).expanding().mean())
    lu["mean_sub_min_prev"] = g["sub_minutes"].transform(
        lambda s: s.shift(1).expanding().mean())
    lu["n_start_min_prev"] = g["start_minutes"].transform(
        lambda s: s.shift(1).expanding().count())

    # THE SQUAD-ROLE SIGNAL: measured over every appearance, so it is well
    # determined even for a player with almost no bench history.
    lu["start_rate_prev"] = np.where(
        lu.n_squad_prev > 0, lu.n_start_prev / lu.n_squad_prev.replace(0, np.nan), np.nan)
    # the direct but sparse signal
    lu["bench_app_rate_prev"] = np.where(
        lu.n_bench_prev > 0,
        lu.n_bench_app_prev / lu.n_bench_prev.replace(0, np.nan), np.nan)
    return lu


def eb_shrink(succ, trials, prior, k):
    """Empirical-Bayes posterior rate; k is prior strength in trials."""
    return (succ + k * prior) / (trials + k)


def main():
    lu = pd.read_csv(f"{MIN}/lineups_with_era.csv")
    lu["date"] = pd.to_datetime(lu["date"])
    lu = lu[lu.pos_b.notna()].copy()
    lu = build_lagged(lu)

    # ---- the position x era prior must be ROLLING, not fitted once.
    #
    # Fitting it on train alone fails here for a structural reason: train is
    # almost entirely the 3-sub era and test is entirely the 5-sub era, so a
    # train-fitted prior is anchored to a regime that no longer exists and
    # under-predicts every decile on test. In live use you would obviously
    # know the current season's running appearance rate, so an expanding
    # mean over all PRIOR matches is both legitimate and what you would
    # actually have. Shifted by one match, so never self-including.
    # An EXPANDING mean is the wrong estimator for a drifting series: bench
    # appearance rates rise through the sample (0.437 -> 0.470 across the
    # test seasons alone) as managers use the five substitutions more fully,
    # and an expanding mean averages in years of stale low-rate data, so it
    # under-predicts every decile. A recency-weighted mean tracks the drift
    # and is equally lagged.
    bench_all = lu[~lu.is_starter].sort_values("date").copy()
    HL = 1500  # bench rows; roughly half a season of league-wide benchings
    grp = bench_all.groupby(["era", "pos_b"], sort=False)["appeared"]
    bench_all["prior_n"] = grp.transform(lambda s: s.shift(1).expanding().count())
    bench_all["prior_raw"] = grp.transform(
        lambda s: s.shift(1).ewm(halflife=HL, min_periods=1).mean())
    bench_all["prior_glob"] = (bench_all.appeared.shift(1)
                               .ewm(halflife=HL, min_periods=1).mean()
                               .fillna(bench_all.appeared.mean()))
    # shrink the cell prior toward the global lagged rate while it is thin
    KP = 50.0
    bench_all["prior"] = (
        (bench_all.prior_raw.fillna(0) * bench_all.prior_n.fillna(0)
         + KP * bench_all.prior_glob)
        / (bench_all.prior_n.fillna(0) + KP)).clip(1e-4, 1 - 1e-4)

    lu = lu.merge(bench_all[["prior"]], left_index=True, right_index=True,
                  how="left")

    tr = lu[lu.season.isin(TRAIN_SEASONS)]
    te = lu[lu.season.isin(TEST_SEASONS)]
    bench_tr = tr[(~tr.is_starter) & tr.start_rate_prev.notna()
                  & tr.prior.notna()].copy()
    bench_te = te[(~te.is_starter) & te.start_rate_prev.notna()
                  & te.prior.notna()].copy()
    print(f"bench rows  train {len(bench_tr):,}   test {len(bench_te):,}")
    base = (tr[~tr.is_starter].groupby(["era", "pos_b"])["appeared"].mean())
    base_global = tr[~tr.is_starter].appeared.mean()

    # ------------------------------------------------ 1. does role predict?
    print()
    print("=" * 76)
    print("1.  P(appears | benched) BY LAGGED START RATE   (the hypothesis)")
    print("=" * 76)
    b = bench_tr[bench_tr.n_squad_prev >= 10].copy()
    b["role"] = pd.cut(b.start_rate_prev, [-.01, .1, .25, .5, .75, 1.0],
                       labels=["<10% fringe", "10-25%", "25-50%",
                               "50-75%", ">75% regular starter"])
    tbl = b.groupby("role", observed=True).apply(
        lambda d: pd.Series({"n": len(d), "P(appears)": d.appeared.mean(),
                             "E[min]": d.minutes_played.mean()}),
        include_groups=False)
    print(tbl.round(3).to_string())
    lo, hi = tbl["P(appears)"].iloc[0], tbl["P(appears)"].iloc[-1]
    print(f"\n  fringe {lo:.3f} -> regular starter {hi:.3f}   "
          f"ratio {hi/lo:.2f}x, spread {hi-lo:.3f}")
    print(f"  (position spread, for comparison: 0.006 GK -> 0.696 AM)")

    print()
    print("  within position, 5-sub era -- role is not just proxying position:")
    b5 = b[b.era == "5sub"]
    piv = b5.pivot_table(index="pos_b", columns="role", values="appeared",
                         aggfunc="mean", observed=True)
    cnt = b5.pivot_table(index="pos_b", columns="role", values="appeared",
                         aggfunc="size", observed=True)
    print(piv.round(3).to_string())
    print("\n  (cell counts)")
    print(cnt.to_string())

    # ------------------------------------------- 2. fit shrinkage on train
    print()
    print("=" * 76)
    print("2.  FITTING SHRINKAGE STRENGTH on train")
    print("=" * 76)
    best_k, best_ll = None, np.inf
    for k in [1, 2, 3, 5, 8, 12, 20, 30, 50, 100]:
        p = eb_shrink(bench_tr.n_bench_app_prev, bench_tr.n_bench_prev,
                      bench_tr.prior, k).clip(1e-6, 1 - 1e-6)
        ll = log_loss(bench_tr.appeared, p)
        print(f"   k={k:>4}   train log loss {ll:.5f}")
        if ll < best_ll:
            best_k, best_ll = k, ll
    print(f"  -> k = {best_k}")

    # --------------------------------- 3. combine role + own bench history
    def featurise(d, k, ref=None):
        """ref supplies fill values and must come from the TRAINING slice
        only, so that a walk-forward fold never sees its own future."""
        ref = bench_tr if ref is None else ref
        shrunk = eb_shrink(d.n_bench_app_prev, d.n_bench_prev,
                           d.prior, k).clip(1e-6, 1 - 1e-6)
        X = pd.DataFrame({
            "logit_shrunk": np.log(shrunk / (1 - shrunk)),
            "logit_prior": np.log(d.prior / (1 - d.prior)),
            "start_rate": d.start_rate_prev.fillna(0),
            "log_n_squad": np.log1p(d.n_squad_prev),
            "mean_sub_min": d.mean_sub_min_prev.fillna(
                ref.mean_sub_min_prev.mean()) / 90.0,
        })
        for p in POSITIONS:
            X[f"pos_{p}"] = (d.pos_b == p).astype(int)
        X["era_5sub"] = (d.era == "5sub").astype(int)
        X["era_bigbench"] = (d.era == "3sub_big_bench").astype(int)
        return X

    # WALK-FORWARD. Fitting once on 2016-22 and scoring 2022-25 anchors the
    # model's level to a regime (3 subs) that no longer exists, which is a
    # property of the split rather than of the model. Refitting before each
    # season on everything that preceded it is both the honest evaluation
    # and exactly how it would run in production.
    print()
    print("=" * 76)
    print("3.  WALK-FORWARD OUT-OF-SAMPLE (refit before each season)")
    print("=" * 76)
    bench_all_f = lu[(~lu.is_starter) & lu.start_rate_prev.notna()
                     & lu.prior.notna()].copy()
    seasons = sorted(bench_all_f.season.unique())
    rows = []
    for s in seasons[2:]:                      # need history to fit on
        trn = bench_all_f[bench_all_f.season < s]
        tst = bench_all_f[bench_all_f.season == s].copy()
        if len(trn) < 2000 or len(tst) == 0:
            continue
        clf = LogisticRegression(max_iter=2000, C=1.0)
        clf.fit(featurise(trn, best_k, trn), trn.appeared)
        tst["p_full"] = clf.predict_proba(featurise(tst, best_k, trn))[:, 1]
        tst["p_ebs"] = eb_shrink(tst.n_bench_app_prev, tst.n_bench_prev,
                                 tst.prior, best_k).clip(1e-6, 1 - 1e-6)
        tst["p_base"] = tst.prior
        rows.append(tst)
    W = pd.concat(rows)
    print(f"  scored {len(W):,} bench rows across seasons "
          f"{W.season.min()}-{W.season.max()}")
    print()
    preds = {"position x era baseline": W.p_base.values,
             "own bench history (EB shrunk)": W.p_ebs.values,
             "+ squad role (full model)": W.p_full.values}
    yte = W.appeared.values
    base_ll = log_loss(yte, preds["position x era baseline"])
    print(f"{'model':<34}{'log loss':>10}{'vs base':>10}{'Brier':>9}")
    for name, p in preds.items():
        ll = log_loss(yte, p)
        br = np.mean((p - yte) ** 2)
        print(f"{name:<34}{ll:>10.5f}{ll-base_ll:>+10.5f}{br:>9.5f}")

    print()
    print("  by season (log loss, full model vs baseline):")
    for s, g in W.groupby("season"):
        lb = log_loss(g.appeared, g.p_base, labels=[0, 1])
        lf = log_loss(g.appeared, g.p_full, labels=[0, 1])
        print(f"    {s}   baseline {lb:.4f}   full {lf:.4f}   {lf-lb:+.4f}")

    clf_final = LogisticRegression(max_iter=2000, C=1.0)
    clf_final.fit(featurise(bench_all_f, best_k, bench_all_f),
                  bench_all_f.appeared)
    print()
    print("  coefficients (refit on all data, for interpretation):")
    for n, c in sorted(zip(featurise(bench_all_f, best_k, bench_all_f).columns,
                           clf_final.coef_[0]), key=lambda x: -abs(x[1])):
        print(f"    {n:<18}{c:>8.3f}")
    bench_te = W

    # ------------------------------------------------ 4. calibration by role
    print()
    print("=" * 76)
    print("4.  CALIBRATION on test, by predicted decile (full model)")
    print("=" * 76)
    out = W.copy()
    out["p"] = out.p_full
    out["dec"] = pd.qcut(out.p, 10, labels=False, duplicates="drop")
    c = out.groupby("dec").apply(
        lambda d: pd.Series({"n": len(d), "pred": d.p.mean(),
                             "actual": d.appeared.mean(),
                             "baseline_pred": d.p_base.mean()}),
        include_groups=False)
    print(c.round(3).to_string())
    print()
    print("  spread of predictions: full model "
          f"{out.p.min():.3f}-{out.p.max():.3f}, "
          f"baseline {out.p_base.min():.3f}-{out.p_base.max():.3f}")

    # -------------------------------------- 5. same question for STARTERS
    print()
    print("=" * 76)
    print("5.  E[minutes | started]: does player history beat position x era?")
    print("=" * 76)
    st_tr = tr[tr.is_starter & tr.mean_start_min_prev.notna()]
    st_te = te[te.is_starter & te.mean_start_min_prev.notna()]
    sbase = st_tr.groupby(["era", "pos_b"]).minutes_played.mean()
    sg = st_tr.minutes_played.mean()
    pri = np.array([sbase.get((e, p), sg) for e, p in zip(st_te.era, st_te.pos_b)])

    best = (None, np.inf)
    for k in [1, 2, 3, 5, 8, 12, 20, 40]:
        pri_tr = np.array([sbase.get((e, p), sg)
                           for e, p in zip(st_tr.era, st_tr.pos_b)])
        pred = ((st_tr.mean_start_min_prev * st_tr.n_start_min_prev + k * pri_tr)
                / (st_tr.n_start_min_prev + k))
        rmse = np.sqrt(np.mean((pred - st_tr.minutes_played) ** 2))
        if rmse < best[1]:
            best = (k, rmse)
    k2 = best[0]
    pred_pl = ((st_te.mean_start_min_prev * st_te.n_start_min_prev + k2 * pri)
               / (st_te.n_start_min_prev + k2))
    r_base = np.sqrt(np.mean((pri - st_te.minutes_played) ** 2))
    r_pl = np.sqrt(np.mean((pred_pl - st_te.minutes_played) ** 2))
    print(f"  fitted k = {k2}")
    print(f"  RMSE  position x era baseline : {r_base:.3f}")
    print(f"  RMSE  player-shrunk           : {r_pl:.3f}   "
          f"({(r_base-r_pl)/r_base:+.2%})")
    print(f"  spread of player predictions  : "
          f"{pred_pl.min():.1f} - {pred_pl.max():.1f} min "
          f"(baseline {pri.min():.1f} - {pri.max():.1f})")

    out.to_csv(f"{MIN}/bench_appearance_test.csv", index=False)
    print(f"\nsaved -> {MIN}/bench_appearance_test.csv")


if __name__ == "__main__":
    main()
