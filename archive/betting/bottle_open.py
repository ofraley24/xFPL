"""Same flags against the Pinnacle OPENING price (football-data's pre-closing snapshot), and ROI at
opening odds. If the market only learns the pressure effect late, the edge would sit in the early price."""
import numpy as np, pandas as pd
from bottle_features import load
import bottle_hypotheses as bh
o = load("open")
o = o[(o.season >= 2014) & (o.season <= 2025) & o.time_known].copy()
o["odds_fav_open"] = np.where(o.fav_home == 1, pd.to_numeric(o.PSH, errors="coerce"), pd.to_numeric(o.PSA, errors="coerce"))
o["odds_D_open"] = pd.to_numeric(o.PSD, errors="coerce")
def z(d, t, p):
    y, q = d[t].values, d[p].values
    return (y - q).mean() * 100, (y - q).sum() / np.sqrt((q * (1 - q)).sum())
rows = []
for f in bh.FLAGS:
    s = o[o[f] == 1]
    r = {"flag": f}
    for nm, m in (("D", s.season <= 2019), ("H", s.season >= 2020)):
        d = s[m]
        if len(d) < 30: continue
        r[f"n_{nm}"] = len(d)
        r[f"fav_xs_{nm}"], r[f"z_fav_{nm}"] = [round(v, 2) for v in z(d, "fav_win", "p_fav")]
        r[f"draw_xs_{nm}"], r[f"z_draw_{nm}"] = [round(v, 2) for v in z(d, "draw", "p_draw")]
        r[f"roi_backfav_{nm}"] = round(np.nanmean(np.where(d.fav_win == 1, d.odds_fav_open - 1, -1.0)) * 100, 1)
        r[f"roi_backdraw_{nm}"] = round(np.nanmean(np.where(d.draw == 1, d.odds_D_open - 1, -1.0)) * 100, 1)
    rows.append(r)
t = pd.DataFrame(rows).set_index("flag")
pd.set_option("display.width", 250)
print("Against Pinnacle OPEN. baseline back-fav ROI at open: D",
      round(np.nanmean(np.where(o[o.season<=2019].fav_win==1, o[o.season<=2019].odds_fav_open-1, -1))*100,2),
      "H", round(np.nanmean(np.where(o[o.season>=2020].fav_win==1, o[o.season>=2020].odds_fav_open-1, -1))*100,2))
print(t.to_string())
hits = [(f, tg, r[f"z_{tg}_D"], r[f"z_{tg}_H"]) for f, r in t.iterrows() for tg in ("fav", "draw")
        if pd.notna(r.get(f"z_{tg}_D")) and abs(r[f"z_{tg}_D"]) > 1.96 and pd.notna(r.get(f"z_{tg}_H"))
        and np.sign(r[f"z_{tg}_H"]) == np.sign(r[f"z_{tg}_D"]) and abs(r[f"z_{tg}_H"]) > 1.645]
print("replicated vs open:", hits or "none")
