"""Independent older sample: Bet365 pre-match odds, seasons 2005/06-2013/14 (no kick-off times, so
only table-state flags). Also Pinnacle open->close movement in the modern era."""
import numpy as np, pandas as pd
from bottle_features import load
c = load("b365")
c = c[(c.season >= 2005) & (c.season <= 2013)]
FL = ["fav_title_race", "fav_title_race_late", "fav_last_fav_drop", "fav_crisis", "big_vs_big", "dog_rel_late",
      "dog_dead_late", "fav_dead_late", "both_dead"]
def z(d, t, p):
    y, q = d[t].values, d[p].values
    return (y - q).mean() * 100, (y - q).sum() / np.sqrt((q * (1 - q)).sum())
print(f"Bet365 2005-2013, n={len(c)}; baseline: draw {z(c,'draw','p_draw')[0]:+.2f}pp, fav win {z(c,'fav_win','p_fav')[0]:+.2f}pp (z {z(c,'fav_win','p_fav')[1]:+.2f})")
for pop_name, pop in (("all", c), ("top", c[c.top_club_fav == 1])):
    for f in FL:
        d = pop[pop[f] == 1]
        if len(d) < 30: continue
        dx, dz = z(d, "draw", "p_draw"); fx, fz = z(d, "fav_win", "p_fav")
        print(f"  {pop_name:3s} {f:22s} n={len(d):5d}  draw {dx:+6.2f}pp (z {dz:+.2f})  fav win {fx:+6.2f}pp (z {fz:+.2f})")

# Market movement: Pinnacle open -> close draw/fav probability, by flag (modern era)
m = load("close")
m = m[(m.season >= 2014) & (m.season <= 2025) & m.time_known & m.poD.notna()]
fav_home = m.mH >= m.mA
m["po_fav"] = np.where(fav_home, m.poH, m.poA)
m["dfav"] = (m.p_fav - m.po_fav) * 100
m["ddraw"] = (m.p_draw - m.poD) * 100
print("\nPinnacle open -> close movement (pp), flagged vs unflagged favourites (modern era):")
for f in ["fav_title_rival_won", "fav_title_rival_dropped", "fav_race_rival_won", "fav_race_rival_dropped",
          "fav_last_in_race", "super_sunday", "fav_title_race_late", "fav_last_fav_drop"]:
    a, b = m[m[f] == 1], m[m[f] == 0]
    print(f"  {f:24s} n={len(a):5d}  fav {a.dfav.mean():+.2f} vs {b.dfav.mean():+.2f}   draw {a.ddraw.mean():+.2f} vs {b.ddraw.mean():+.2f}")
