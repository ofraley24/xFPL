"""Pre-registered 'bottling' hypotheses vs the Pinnacle closing price.

For each flag: within the flagged matches, actual draw rate and favourite win
rate against what the devigged Pinnacle close implied. z = residual sum /
sqrt(sum p(1-p)). Discovery seasons 2014/15-2019/20, holdout 2020/21-2025/26.
Also flat-stake ROI of backing the draw / laying the favourite at the closing
Pinnacle odds (no commission; Pinnacle's own margin is in the odds).
"""
import numpy as np, pandas as pd
from scipy.stats import norm
from bottle_features import load

c = load("close")
c = c[(c.season >= 2014) & (c.season <= 2025) & c.time_known & (c.ov_close < 1.1)].copy()
DISC = c.season <= 2019
HOLD = c.season >= 2020
FLAGS = ["super_sunday", "prime_time", "solo", "fav_plays_last", "fri_mon", "early_ko",
         "fav_title_race", "fav_title_race_late", "fav_title_rival_won", "fav_title_rival_dropped",
         "fav_race_rival_won", "fav_race_rival_dropped", "fav_last_in_race", "prime_x_race",
         "big_vs_big", "fav_last_fav_drop", "fav_crisis", "dog_rel_late", "dog_dead_late",
         "fav_dead_late", "both_dead"]


def stats(d, target, p):
    y, q = d[target].values, d[p].values
    n = len(y)
    if n < 30:
        return n, np.nan, np.nan, np.nan
    res = (y - q).sum()
    z = res / np.sqrt((q * (1 - q)).sum())
    return n, y.mean(), q.mean(), z


def roi(d, kind):
    if kind == "back_draw":
        o, w = d.odds_D.values, d.draw.values
        r = np.where(w == 1, o - 1, -1.0)
    else:  # lay favourite, per unit of backer's stake
        o, w = d.odds_fav.values, d.fav_win.values
        r = np.where(w == 1, -(o - 1), 1.0)
    return np.nanmean(r)


def table(pop, label):
    print(f"\n=== {label} ===")
    for nm, msk in (("all", np.ones(len(pop), bool)), ("discovery 14-19", DISC[pop.index].values), ("holdout 20-25", HOLD[pop.index].values)):
        d = pop[msk]
        n, yd, qd, zd = stats(d, "draw", "p_draw")
        _, yf, qf, zf = stats(d, "fav_win", "p_fav")
        print(f"  baseline {nm:16s} n={n:6d}  draw {yd:.4f} vs {qd:.4f} (z {zd:+.2f})  fav win {yf:.4f} vs {qf:.4f} (z {zf:+.2f})")
    rows = []
    for f in FLAGS:
        sub = pop[pop[f] == 1]
        r = {"flag": f}
        for nm, msk in (("D", DISC), ("H", HOLD)):
            d = sub[msk[sub.index].values]
            n, yd, qd, zd = stats(d, "draw", "p_draw")
            _, yf, qf, zf = stats(d, "fav_win", "p_fav")
            r[f"n_{nm}"] = n
            r[f"draw_xs_{nm}"] = (yd - qd) * 100 if n >= 30 else np.nan
            r[f"z_draw_{nm}"] = zd
            r[f"favwin_xs_{nm}"] = (yf - qf) * 100 if n >= 30 else np.nan
            r[f"z_fav_{nm}"] = zf
            r[f"roi_draw_{nm}"] = roi(d, "back_draw") * 100 if n >= 30 else np.nan
            r[f"roi_layfav_{nm}"] = roi(d, "lay_fav") * 100 if n >= 30 else np.nan
        rows.append(r)
    t = pd.DataFrame(rows).set_index("flag")
    pd.set_option("display.width", 250)
    print("\nexcess = actual minus market-implied, percentage points; z vs market; ROI % at Pinnacle close")
    print(t[["n_D", "draw_xs_D", "z_draw_D", "favwin_xs_D", "z_fav_D", "n_H", "draw_xs_H", "z_draw_H", "favwin_xs_H", "z_fav_H"]].round(2).to_string())
    print(t[["roi_draw_D", "roi_layfav_D", "roi_draw_H", "roi_layfav_H"]].round(1).to_string())
    # replication rule: discovery p<0.05 (two-sided) and holdout same sign with p<0.05 (one-sided)
    hits = []
    for f, r in t.iterrows():
        for tgt in ("draw", "fav"):
            zD, zH = r[f"z_{tgt}_D"], r[f"z_{tgt}_H"]
            if np.isfinite(zD) and abs(zD) > 1.96 and np.isfinite(zH) and np.sign(zH) == np.sign(zD) and abs(zH) > 1.645:
                hits.append((f, tgt, round(zD, 2), round(zH, 2)))
    print("\nreplicated (discovery |z|>1.96 and holdout same-sign |z|>1.645):", hits or "none")
    nD = sum(np.isfinite(t[f"z_{x}_D"]).sum() for x in ("draw", "fav"))
    sigD = sum((np.abs(t[f"z_{x}_D"]) > 1.96).sum() for x in ("draw", "fav"))
    sigH = sum((np.abs(t[f"z_{x}_H"]) > 1.96).sum() for x in ("draw", "fav"))
    print(f"tests: {nD} per period; |z|>1.96 in discovery: {sigD}, in holdout: {sigH}; expected by chance ~{0.05*nD:.1f}")
    return t


t_all = table(c, "All matches, favourite = higher Pinnacle-close win probability")
t_top = table(c[c.top_club_fav == 1], "Top clubs: favourite in the top 4 (10+ games played) with P(win) >= 0.5")
t_all.to_csv("bottle_hypotheses_all.csv"); t_top.to_csv("bottle_hypotheses_top.csv")
