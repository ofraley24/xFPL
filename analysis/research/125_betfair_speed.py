"""RESEARCH, diagnosis. How fast do scorer prices take in the line-ups? Trades and size of the move by minute, starters, 2021-22 to 2024-25."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent)); from betfair_lib import *
x=pd.read_parquet(B/"round2_dev.parquet"); s=pd.read_parquet(B/"scorer_prices.parquet",columns=K+["market","sel"],filters=[("season","<=","2024-25")]); x=x.merge(s,on=K,how="left"); x=x[x.market.notna()&x.p0.notna()]
t=pd.read_parquet(B/"ticks.parquet",filters=[("market","in",x.market.unique().tolist())]); t=t[t["min"]<=0].merge(x[["market","sel","season","mod","p0"]],on=["market","sel"]); t=t[(t.price/t.p0<5)&(t.p0/t.price<5)]; t["gap"]=(lg(1/t.price)-lg(1/t.p0)).abs(); t["b"]=pd.cut(t["min"],[-1e6,-1440,-240,-90,-80,-75,-70,-65,-60,-55,-50,-45,-30,-15,0])
t["dir"]=[np.nan]*len(t); r=[]
for (s_,b),g in t.groupby([t.season=="2024-25","b"],observed=True):
    X=D(lg(1/g.price),g["mod"]); z=lg(1/g.p0)-lg(1/g.price); c=np.linalg.lstsq(X,z,rcond=None)[0]; r.append((("2024-25" if s_ else "earlier"),str(b),len(g),g.gap.median(),c[2],np.corrcoef(X@c,z)[0,1]))
print("price changes per minute window; distance of a trade from the last price; how well the model foresees the rest (correlation)"); print(pd.DataFrame(r,columns=["seasons","minutes","price changes","median distance","model weight","correlation"]).round(3).to_string(index=False))
