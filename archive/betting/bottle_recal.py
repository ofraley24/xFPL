"""Same flags, but against a recalibrated market (favourite-longshot bias removed).
Recalibration: logistic on logit(market prob) fitted on discovery seasons only."""
import numpy as np, pandas as pd
from scipy.optimize import minimize
from bottle_features import load
import bottle_hypotheses as bh  # reuses FLAGS (prints its own tables on import)
c = bh.c.copy()
def lg(p): p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p))
def fit(x,y):
    X=np.column_stack([np.ones(len(x)),x])
    f=lambda b:(np.logaddexp(0,X@b)-y*(X@b)).sum()
    return minimize(f,np.array([0,1.0]),method="BFGS").x
D=c.season<=2019
for tgt,p in (("fav_win","p_fav"),("draw","p_draw")):
    b=fit(lg(c.loc[D,p].values),c.loc[D,tgt].values)
    print(f"{tgt}: recalibration fitted on 2014-19: intercept {b[0]:+.3f}, slope {b[1]:.3f}")
    c[p+"_rc"]=1/(1+np.exp(-(b[0]+b[1]*lg(c[p].values))))
H=c.season>=2020
for nm,m in (("holdout",H),):
    d=c[m]
    for tgt,p in (("fav_win","p_fav"),("draw","p_draw")):
        print(f"  {nm} {tgt}: actual {d[tgt].mean():.4f}, raw market {d[p].mean():.4f}, recalibrated {d[p+'_rc'].mean():.4f}")
# back-favourite ROI by favourite probability band at Pinnacle close
print("\nBack the favourite at Pinnacle close, by market P(fav win):")
c["band"]=pd.cut(c.p_fav,[0,0.4,0.5,0.6,0.7,0.8,1])
for per,m in (("2014-19",D),("2020-25",H)):
    d=c[m]; r=np.where(d.fav_win==1,d.odds_fav-1,-1.0)
    print(per, d.assign(r=r).groupby("band",observed=True).r.agg(["size","mean"]).round(4).T.to_string())
print("\nFlags vs RECALIBRATED market (z), discovery D / holdout H")
rows=[]
for pop_name,pop in (("all",c),("top",c[c.top_club_fav==1])):
    for f in bh.FLAGS:
        s=pop[pop[f]==1]
        r={"pop":pop_name,"flag":f}
        for nm,m in (("D",s.season<=2019),("H",s.season>=2020)):
            d=s[m]
            if len(d)<30: continue
            for tgt,p in (("draw","p_draw_rc"),("fav","p_fav_rc")):
                y=d["draw" if tgt=="draw" else "fav_win"].values; q=d[p].values
                r[f"{tgt}_xs_{nm}"]=round((y-q).mean()*100,2); r[f"z_{tgt}_{nm}"]=round((y-q).sum()/np.sqrt((q*(1-q)).sum()),2)
            r[f"n_{nm}"]=len(d)
        rows.append(r)
t=pd.DataFrame(rows)
pd.set_option("display.width",250)
print(t[["pop","flag","n_D","draw_xs_D","z_draw_D","fav_xs_D","z_fav_D","n_H","draw_xs_H","z_draw_H","fav_xs_H","z_fav_H"]].to_string(index=False))
hits=[(r.pop,r.flag,tg,r[f"z_{tg}_D"],r[f"z_{tg}_H"]) for _,r in t.iterrows() for tg in ("draw","fav")
      if pd.notna(r.get(f"z_{tg}_D")) and abs(r[f"z_{tg}_D"])>1.96 and pd.notna(r.get(f"z_{tg}_H")) and np.sign(r[f"z_{tg}_H"])==np.sign(r[f"z_{tg}_D"]) and abs(r[f"z_{tg}_H"])>1.645]
print("replicated:",hits or "none")
c.to_pickle("bottle_analysis.pkl")
