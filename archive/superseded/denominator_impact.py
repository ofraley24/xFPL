#!/usr/bin/env python3
"""
What player-level minutes do to the scorer DENOMINATOR.

denominator-leak.md established the thing that matters: the leak is not the
average inflation (~3%) but its DISPERSION (p10 0.887, p90 1.201). A
constant rescale would be absorbed by any threshold; a varying one will not
be, and it is what made the rule preferentially select inflated rows.

So the test of player-level minutes is not "is the mean better" but "does
squad-level expected minutes get tighter around the truth". There is an
exact truth to compare against, and nothing in the fitting used it: a team
plays 11 players for 90 minutes, so every team-match has exactly 990
outfield-equivalent minutes to distribute (less when a red card is shown).
"""
import numpy as np
import pandas as pd

MIN = "/home/claude/work/minutes"

W = pd.read_csv(f"{MIN}/bench_appearance_test.csv")   # bench rows, walk-forward
lu = pd.read_csv(f"{MIN}/lineups_with_era.csv")
lu["date"] = pd.to_datetime(lu["date"])

# --- expected sub minutes, conditional on appearing, by era x position
cond = (lu[(~lu.is_starter) & (lu.minutes_played > 0)]
        .groupby(["era", "pos_b"]).minutes_played.mean())
cond_g = lu[(~lu.is_starter) & (lu.minutes_played > 0)].minutes_played.mean()

# --- starters: position x era mean, and a player-level shrunk version
st = lu[lu.is_starter].sort_values(["player", "date"]).copy()
g = st.groupby("player", sort=False)["minutes_played"]
st["pl_mean_prev"] = g.transform(lambda s: s.shift(1).expanding().mean())
st["pl_n_prev"] = g.transform(lambda s: s.shift(1).expanding().count())
sbase = st.groupby(["era", "pos_b"]).minutes_played.mean()
sg = st.minutes_played.mean()
st["prior_min"] = [sbase.get((e, p), sg) for e, p in zip(st.era, st.pos_b)]
K = 12.0
st["exp_min_player"] = ((st.pl_mean_prev.fillna(st.prior_min) * st.pl_n_prev.fillna(0)
                         + K * st.prior_min) / (st.pl_n_prev.fillna(0) + K))
st["exp_min_posera"] = st.prior_min

# --- bench: position x era vs the walk-forward player-level model
b = W.copy()
b["cond_min"] = [cond.get((e, p), cond_g) for e, p in zip(b.era, b.pos_b)]
b["exp_min_posera"] = b.p_base * b.cond_min
b["exp_min_player"] = b.p_full * b.cond_min

keys = ["game_id", "team"]
S = st.groupby(keys)[["exp_min_player", "exp_min_posera", "minutes_played"]].sum()
B = b.groupby(keys)[["exp_min_player", "exp_min_posera", "minutes_played"]].sum()
T = S.join(B, how="inner", lsuffix="_st", rsuffix="_bn")

T["total_player"] = T.exp_min_player_st + T.exp_min_player_bn
T["total_posera"] = T.exp_min_posera_st + T.exp_min_posera_bn
T["actual"] = T.minutes_played_st + T.minutes_played_bn

# restrict to the walk-forward scored period and clean 990-minute matches
T = T[(T.actual >= 985) & (T.actual <= 995)]
print(f"team-matches compared: {len(T):,}\n")

print("=" * 72)
print("SQUAD TOTAL EXPECTED MINUTES vs the 990 identity")
print("=" * 72)
print(f"{'method':<28}{'mean':>9}{'sd':>8}{'p10':>8}{'p90':>8}{'|err|':>8}")
for name, col in (("position x era", "total_posera"),
                  ("player-level", "total_player")):
    r = T[col] / 990.0
    print(f"{name:<28}{r.mean():>9.4f}{r.std():>8.4f}"
          f"{r.quantile(.1):>8.4f}{r.quantile(.9):>8.4f}"
          f"{(r - 1).abs().mean():>8.4f}")

print()
print("  The mean is similar; the DISPERSION is the point. Ratio of")
print("  p90-p10 spreads:")
rp = T.total_posera / 990.0
rl = T.total_player / 990.0
sp_p = rp.quantile(.9) - rp.quantile(.1)
sp_l = rl.quantile(.9) - rl.quantile(.1)
print(f"    position x era  p90-p10 = {sp_p:.4f}")
print(f"    player-level    p90-p10 = {sp_l:.4f}   ({sp_l/sp_p:.2f}x)")

print()
print("=" * 72)
print("PER-PLAYER DISCRIMINATION (what the denominator is built from)")
print("=" * 72)
print(f"{'':<28}{'min':>9}{'p10':>9}{'median':>9}{'p90':>9}{'max':>9}")
for name, col in (("bench, position x era", "exp_min_posera"),
                  ("bench, player-level", "exp_min_player")):
    v = b[col]
    print(f"{name:<28}{v.min():>9.2f}{v.quantile(.1):>9.2f}"
          f"{v.median():>9.2f}{v.quantile(.9):>9.2f}{v.max():>9.2f}")
for name, col in (("starter, position x era", "exp_min_posera"),
                  ("starter, player-level", "exp_min_player")):
    v = st[col]
    print(f"{name:<28}{v.min():>9.2f}{v.quantile(.1):>9.2f}"
          f"{v.median():>9.2f}{v.quantile(.9):>9.2f}{v.max():>9.2f}")

print()
print("=" * 72)
print("ACCURACY OF PER-PLAYER EXPECTED MINUTES (bench rows, walk-forward)")
print("=" * 72)
for name, col in (("position x era", "exp_min_posera"),
                  ("player-level", "exp_min_player")):
    e = b[col] - b.minutes_played
    print(f"  {name:<20} RMSE {np.sqrt((e**2).mean()):>7.3f}   "
          f"MAE {e.abs().mean():>7.3f}   bias {e.mean():>+7.3f}")
