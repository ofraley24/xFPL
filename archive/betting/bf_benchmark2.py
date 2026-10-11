import pandas as pd, numpy as np
from scipy.optimize import minimize
rng=np.random.default_rng(5)
j=pd.read_pickle("bf_eval.pkl")
j=j[j.ok_t45&j.ok_close&j.pD_M0rho.notna()].copy()
j["date"]=pd.to_datetime(j.date)
y=j.y.values; Y=np.eye(3)[y]; isd=(y==1).astype(float)
def sc(P):
    p=np.clip(P,1e-9,1); ll=-np.log(p[np.arange(len(p)),y])
    cum=np.cumsum(p,1)[:,:2]; ob=np.cumsum(Y,1)[:,:2]; rps=((cum-ob)**2).sum(1)/2
    dll=-(isd*np.log(p[:,1])+(1-isd)*np.log(1-p[:,1]))
    return ll,rps,dll
M={"model (DC, M0rho)":j[["pH_M0rho","pD_M0rho","pA_M0rho"]].values,
   "model + club state (M3)":j[["pH_M3","pD_M3","pA_M3"]].values,
   "T-45 market":j[["mH_t45","mD_t45","mA_t45"]].values,
   "closing market":j[["mH_close","mD_close","mA_close"]].values}
def report(mask,label):
    print(f"\n=== {label}: n={mask.sum()}, draw rate {isd[mask].mean():.4f} ===")
    print(f"{'':26s}{'1X2 logloss':>12s}{'RPS':>9s}{'draw ll':>9s}{'mean P(D)':>10s}")
    for k,P in M.items():
        ll,rps,dll=sc(P)
        print(f"{k:26s}{ll[mask].mean():12.5f}{rps[mask].mean():9.5f}{dll[mask].mean():9.5f}{P[mask,1].mean():10.4f}")
def boot(a,b,mask,n=2000):
    d=(a-b)[mask]; bs=np.array([d[rng.integers(0,len(d),len(d))].mean() for _ in range(n)])
    return d.mean(),np.percentile(bs,[2.5,97.5]),(bs>0).mean()
full=np.ones(len(j),bool); te=(j.date>="2024-08-01").values
report(full,"all matched 2017-2025 (EPL, La Liga, Bundesliga)")
report(te,"held-out window 2024-08 onward")
for lab,mask in (("all",full),("held-out",te)):
    print(f"\nPaired gap, model minus T-45 market ({lab}); positive = model worse; P(model worse)")
    s_m=sc(M["model (DC, M0rho)"]); s_t=sc(M["T-45 market"]); s_c=sc(M["closing market"])
    for n,i in (("1X2 logloss",0),("RPS",1),("draw logloss",2)):
        d,ci,pw=boot(s_m[i],s_t[i],mask); print(f"  {n:13s}{d:+.5f}  [{ci[0]:+.5f}, {ci[1]:+.5f}]  {pw:.1%}")
    print(f"  T-45 vs closing: 1X2 ll {boot(s_t[0],s_c[0],mask)[0]:+.5f}, RPS {boot(s_t[1],s_c[1],mask)[0]:+.5f}")
def lg(p): p=np.clip(p,1e-6,1-1e-6); return np.log(p/(1-p))
def fit(X,yv):
    f=lambda b:(np.logaddexp(0,X@b)-yv*(X@b)).sum(), lambda b:X.T@(1/(1+np.exp(-X@b))-yv)
    return minimize(lambda b:f[0](b),np.zeros(X.shape[1]),jac=lambda b:f[1](b),method="L-BFGS-B").x
for lab,mask in (("all",full),("held-out",te)):
    print(f"\nConditional regression, draw outcome ({lab}): 1[draw] ~ logit(P_market_t45) + logit(P_model)")
    X=np.column_stack([np.ones(mask.sum()),lg(M["T-45 market"][mask,1]),lg(M["model (DC, M0rho)"][mask,1])]); yy=isd[mask]
    c=fit(X,yy); bs=np.array([fit(X[r],yy[r]) for r in (rng.integers(0,len(yy),len(yy)) for _ in range(600))])
    for n,k in (("intercept",0),("market",1),("model",2)):
        print(f"  {n:9s}{c[k]:+.3f}  [{np.percentile(bs[:,k],2.5):+.3f}, {np.percentile(bs[:,k],97.5):+.3f}]")
# draw calibration by market-implied draw prob quintile
print("\nDraw: market T-45 vs model vs actual by market-implied draw quintile (all)")
q=pd.qcut(M["T-45 market"][:,1],5,labels=False)
for k in range(5):
    m=q==k; print(f"  Q{k+1}: n={m.sum():5d} market {M['T-45 market'][m,1].mean():.4f} model {M['model (DC, M0rho)'][m,1].mean():.4f} actual {isd[m].mean():.4f}")
# disagreement quartiles
dis=(M["model (DC, M0rho)"][:,1]-M["T-45 market"][:,1])
qq=pd.qcut(np.abs(dis),4,labels=False); s_m=sc(M["model (DC, M0rho)"]); s_t=sc(M["T-45 market"])
print("\nBy |model-market| draw disagreement quartile: draw-logloss gap (model-market)")
for k in range(4):
    m=qq==k; print(f"  Q{k+1}: n={m.sum()} {(s_m[2]-s_t[2])[m].mean():+.5f}")
# betting sim on draw: back draw when model P(D) - market P(D) > thr at T-45 price; also lay
print("\nFlat-stake draw betting at the T-45 last-traded price, 5% commission on net winnings")
P45=j.ltp_t45_draw.values
for thr in (0.0,0.01,0.02,0.04):
    for side in ("back","lay"):
        sel=(dis>thr) if side=="back" else (dis<-thr)
        if side=="back":
            pnl=np.where(isd==1,(P45-1)*0.95,-1.0)
        else:
            pnl=np.where(isd==1,-(P45-1),0.95)  # 1 unit backer's stake risk is (odds-1); stake 1 -> win 0.95
        r=pnl[sel]; 
        if len(r)<30: print(f"  {side} thr {thr:.2f}: n={len(r)}"); continue
        bs=np.array([r[rng.integers(0,len(r),len(r))].mean() for _ in range(1000)])
        print(f"  {side} thr {thr:.2f}: n={len(r):5d} ROI {r.mean():+.4f}  [{np.percentile(bs,2.5):+.4f}, {np.percentile(bs,97.5):+.4f}]")
j.to_pickle("bf_eval_final.pkl")
