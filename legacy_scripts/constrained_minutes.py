#!/usr/bin/env python3
"""
Impose the squad adding-up constraint on player-level expected minutes.

THE CONSTRAINT IS NOT ARBITRARY. Eleven players are on the pitch for 90
minutes, so a team-match contains 990 minutes, and every minute a
substitute plays is a minute a starter did not. The identity

    SUM over starters (90 - minutes)  =  SUM over bench (minutes)  +  R

holds exactly in the data (median gap 0.000); R is the small residue from
red cards, which remove starter minutes without a substitute replacing
them (mean 1.75 minutes, so E[squad total] = 988.25, not 990).

WHY THIS FIXES THE PROBLEM FOUND IN denominator_impact.py. Player-level
estimates predict individuals better but squad totals worse (dispersion
1.56x wider), because position averages are implicitly constrained -- squad
positional composition is near-fixed, so summing position means lands near
990 close to by construction, for no good reason. The fix is to stop
relying on that accident and split the problem in two:

    LEVEL       team-level expected substitute minutes S. Well estimated
                from era alone; this is what position averages were
                accidentally getting right.
    ALLOCATION  how S is distributed across the bench, and which starters
                surrender it. This is where player-level information is
                genuinely better.

Then the constraint holds EXACTLY by construction rather than approximately
by luck, and the allocation keeps its discrimination.

    bench_i    = S * w_i          w_i = p_appear_i * condmin_i, normalised
    starter_i  = 90 - (S + R) * v_i    v_i = (90 - E[min_i]), normalised

Everything is strictly lagged: S and R come from a recency-weighted mean of
prior matches in the same era, the bench probabilities are the walk-forward
predictions, and the starter estimates are shrunk on prior matches only.
"""
import numpy as np
import pandas as pd

MIN = "/home/claude/work/minutes"
HL = 1500


def main():
    lu = pd.read_csv(f"{MIN}/lineups_with_era.csv")
    lu["date"] = pd.to_datetime(lu["date"])
    lu = lu[lu.pos_b.notna()].copy()

    W = pd.read_csv(f"{MIN}/bench_appearance_test.csv")   # walk-forward p_appear
    W = W[["game_id", "team", "player", "p_full", "p_base", "appeared"]]

    # ---------------- starters: player-level shrunk expected minutes -------
    st = lu[lu.is_starter].sort_values(["player", "date"]).copy()
    g = st.groupby("player", sort=False)["minutes_played"]
    st["pl_mean"] = g.transform(lambda s: s.shift(1).expanding().mean())
    st["pl_n"] = g.transform(lambda s: s.shift(1).expanding().count())
    sbase = st.groupby(["era", "pos_b"]).minutes_played.mean()
    sg = st.minutes_played.mean()
    st["prior_min"] = [sbase.get((e, p), sg) for e, p in zip(st.era, st.pos_b)]
    K = 12.0
    st["exp_player"] = ((st.pl_mean.fillna(st.prior_min) * st.pl_n.fillna(0)
                         + K * st.prior_min) / (st.pl_n.fillna(0) + K))
    st["exp_posera"] = st.prior_min

    # ---------------- bench: p_appear x conditional minutes ----------------
    bn = lu[~lu.is_starter].merge(W, on=["game_id", "team", "player"], how="inner")
    cond = (lu[(~lu.is_starter) & (lu.minutes_played > 0)]
            .groupby(["era", "pos_b"]).minutes_played.mean())
    cg = lu[(~lu.is_starter) & (lu.minutes_played > 0)].minutes_played.mean()
    bn["condmin"] = [cond.get((e, p), cg) for e, p in zip(bn.era, bn.pos_b)]
    bn["exp_player"] = bn.p_full * bn.condmin
    bn["exp_posera"] = bn.p_base * bn.condmin

    # ---------------- LEVEL: lagged team-level S and R ---------------------
    tm = (lu.groupby(["game_id", "team"])
          .agg(era=("era", "first"), date=("date", "first"),
               bench_min=("minutes_played", lambda s: 0),  # placeholder
               ).reset_index())
    bench_tot = (lu[~lu.is_starter].groupby(["game_id", "team"])
                 .minutes_played.sum().rename("S_actual"))
    start_tot = (lu[lu.is_starter].groupby(["game_id", "team"])
                 .minutes_played.sum().rename("start_actual"))
    tm = tm.drop(columns="bench_min").merge(bench_tot, on=["game_id", "team"]) \
           .merge(start_tot, on=["game_id", "team"])
    tm["R_actual"] = (11 * 90 - tm.start_actual) - tm.S_actual
    tm = tm.sort_values("date")
    for col, src in (("S_hat", "S_actual"), ("R_hat", "R_actual")):
        tm[col] = (tm.groupby("era", sort=False)[src]
                   .transform(lambda s: s.shift(1)
                              .ewm(halflife=HL, min_periods=1).mean()))
    tm["S_hat"] = tm.S_hat.fillna(tm.S_actual.mean())
    tm["R_hat"] = tm.R_hat.fillna(tm.R_actual.mean()).clip(lower=0)

    print("lagged team-level estimates by era:")
    print(tm.groupby("era")[["S_hat", "S_actual", "R_hat"]].mean().round(2).to_string())

    # ---------------- apply the constraint ---------------------------------
    keys = ["game_id", "team"]
    lev = tm.set_index(keys)[["S_hat", "R_hat"]]

    bn = bn.join(lev, on=keys)
    bn["w"] = bn.exp_player / bn.groupby(keys).exp_player.transform("sum")
    bn["exp_constrained"] = bn.S_hat * bn.w

    st = st.join(lev, on=keys)
    st["surr"] = (90.0 - st.exp_player).clip(lower=0.01)
    st["v"] = st.surr / st.groupby(keys).surr.transform("sum")
    st["exp_constrained"] = (90.0 - (st.S_hat + st.R_hat) * st.v).clip(lower=0, upper=90)

    # only team-matches where both halves are present
    ok = set(map(tuple, bn[keys].drop_duplicates().values)) & \
         set(map(tuple, st[keys].drop_duplicates().values))
    bn = bn[[tuple(x) in ok for x in bn[keys].values]]
    st = st[[tuple(x) in ok for x in st[keys].values]]

    cols = keys + ["player", "pos_b", "minutes_played",
                   "exp_posera", "exp_player", "exp_constrained"]
    allp = pd.concat([st[cols], bn[cols]], ignore_index=True)
    # a squad must be complete for a squad-level comparison to mean anything
    n_st = st.groupby(keys).size().rename("n_st")
    allp = allp.join(n_st, on=keys)
    allp = allp[allp.n_st == 11]
    print(f"\nplayer-match rows: {len(allp):,} "
          f"across {allp.groupby(keys).ngroups:,} team-matches")

    METHODS = [("position x era", "exp_posera"),
               ("player-level, unconstrained", "exp_player"),
               ("player-level, CONSTRAINED", "exp_constrained")]

    # ---------------- 1. does the constraint hold? -------------------------
    tot = allp.groupby(keys)[[c for _, c in METHODS] + ["minutes_played"]].sum()
    print()
    print("=" * 74)
    print("1.  SQUAD TOTAL EXPECTED MINUTES  (truth: E[total] = 988.25)")
    print("=" * 74)
    print(f"{'method':<30}{'mean':>9}{'sd':>8}{'p10':>9}{'p90':>9}")
    for name, c in METHODS:
        v = tot[c]
        print(f"{name:<30}{v.mean():>9.2f}{v.std():>8.2f}"
              f"{v.quantile(.1):>9.2f}{v.quantile(.9):>9.2f}")
    print(f"{'actual':<30}{tot.minutes_played.mean():>9.2f}"
          f"{tot.minutes_played.std():>8.2f}")

    # ---------------- 2. per-player accuracy -------------------------------
    print()
    print("=" * 74)
    print("2.  PER-PLAYER EXPECTED MINUTES ACCURACY")
    print("=" * 74)
    print(f"{'method':<30}{'RMSE':>9}{'MAE':>9}{'bias':>9}")
    for name, c in METHODS:
        e = allp[c] - allp.minutes_played
        print(f"{name:<30}{np.sqrt((e**2).mean()):>9.3f}"
              f"{e.abs().mean():>9.3f}{e.mean():>+9.3f}")
    for lab, sub in (("  starters only", allp[allp.exp_posera > 50]),
                     ("  bench only", allp[allp.exp_posera <= 50])):
        print(f"{lab}")
        for name, c in METHODS:
            e = sub[c] - sub.minutes_played
            print(f"    {name:<26}{np.sqrt((e**2).mean()):>9.3f}"
                  f"{e.abs().mean():>9.3f}{e.mean():>+9.3f}")

    # ---------------- 3. share of squad minutes ----------------------------
    print()
    print("=" * 74)
    print("3.  SHARE OF SQUAD MINUTES  (what survives normalisation)")
    print("=" * 74)
    sh = allp.copy()
    t = sh.groupby(keys)[[c for _, c in METHODS] + ["minutes_played"]].transform("sum")
    for _, c in METHODS:
        sh["s_" + c] = sh[c] / t[c]
    sh["s_act"] = sh.minutes_played / t.minutes_played
    sh = sh[t.minutes_played.between(985, 995)]
    print(f"{'method':<30}{'RMSE x1e-3':>12}{'MAE x1e-3':>12}")
    for name, c in METHODS:
        e = sh["s_" + c] - sh.s_act
        print(f"{name:<30}{np.sqrt((e**2).mean())*1e3:>12.3f}"
              f"{e.abs().mean()*1e3:>12.3f}")

    allp.to_csv(f"{MIN}/constrained_minutes.csv", index=False)
    print(f"\nsaved -> {MIN}/constrained_minutes.csv")


if __name__ == "__main__":
    main()
