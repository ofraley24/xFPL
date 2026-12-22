"""Frozen availability model with and without next_gap_days (looks at the next kickoff). Reuses 33 up to its fits."""
import sys; from pathlib import Path; H0=Path(__file__).parent; sys.path.insert(0,str(H0))
src=(H0/"33_avail_tune.py").read_text(encoding="utf8").replace("Path(__file__)","Path(%r)"%str(H0/"33_avail_tune.py")).split("p1=G(")[0]
exec(src)
ps=(("a",dict(seed=2,it=350,lr=.035,lv=10,ms=300,l2=10)),)
f=lambda X:sum([G(X,1,220,.05,16,200,5),G(X,2,350,.035,10,300,10),G(X,3,250,.05,8,400,20)])/3
a=f(X2); b=f(X2.drop(columns="ng")); print(ts,"with %.4f without %.4f"%(ll(a),ll(b)), "ng==7 filled:",d.loc[te,"next_gap_days"].isna().mean().round(4))
