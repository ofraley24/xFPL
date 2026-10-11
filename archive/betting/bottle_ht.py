"""In-play version of 'bottling': when the favourite leads at half-time, does it convert less often in
pressure contexts than favourites of the same pre-match strength? (Descriptive: no in-play prices here.)"""
import numpy as np, pandas as pd, glob, warnings
from scipy.optimize import minimize
from bottle_features import load
warnings.filterwarnings("ignore")
ht = []
for f in glob.glob("football_data/*/*.csv"):
    d = pd.read_csv(f, encoding="utf-8-sig", encoding_errors="replace", on_bad_lines="skip")
    if "HTHG" not in d: continue
    d = d[["Div", "Date", "HomeTeam", "HTHG", "HTAG"]]; ht.append(d)
ht = pd.concat(ht).dropna().drop_duplicates(["Div", "Date", "HomeTeam"])
c = load("close")
c = c[(c.season >= 2014) & (c.season <= 2025) & c.time_known].merge(ht, on=["Div", "Date", "HomeTeam"], how="left")
c = c[c.HTHG.notna()]
fh = c.fav_home == 1
c["fav_ht_margin"] = np.where(fh, c.HTHG - c.HTAG, c.HTAG - c.HTHG)
lead = c[c.fav_ht_margin == 1].copy()   # favourite 1 up at half-time
def lg(p): p = np.clip(p, 1e-6, 1-1e-6); return np.log(p/(1-p))
def fit(X, y):
    X = np.column_stack([np.ones(len(y)), X])
    f = lambda b: (np.logaddexp(0, X@b) - y*(X@b)).sum()
    return minimize(f, np.zeros(X.shape[1]), method="BFGS")
y = lead.fav_win.values
base = fit(lg(lead.p_fav.values)[:, None], y)
print(f"favourite 1-0 up at HT: n={len(lead)}, converts {y.mean():.3f}")
print(f"{'flag':24s}{'n':>6s}{'convert':>9s}{'expected':>10s}{'diff pp':>9s}{'z':>7s}")
b = base.x
pexp = 1/(1+np.exp(-(b[0] + b[1]*lg(lead.p_fav.values))))
for f in ["fav_title_race", "fav_title_race_late", "fav_title_rival_won", "fav_race_rival_won", "fav_race_rival_dropped",
          "fav_last_in_race", "super_sunday", "prime_time", "solo", "big_vs_big", "fav_last_fav_drop", "fav_crisis", "dog_rel_late", "top_club_fav"]:
    m = (lead[f] == 1).values
    if m.sum() < 30: continue
    r = (y[m] - pexp[m]); zz = r.sum()/np.sqrt((pexp[m]*(1-pexp[m])).sum())
    print(f"{f:24s}{m.sum():6d}{y[m].mean():9.3f}{pexp[m].mean():10.3f}{r.mean()*100:+9.2f}{zz:+7.2f}")
