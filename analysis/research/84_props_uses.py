"""Two further uses of player prices, blocks of six gameweeks, coefficients from earlier blocks: (1) fixed-weight blend of rates; (2) who starts. 84_props_uses.py <season>"""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd; from scipy.special import gammaln; from sklearn.linear_model import LogisticRegression as LR; from sklearn.preprocessing import StandardScaler; from sklearn.pipeline import make_pipeline
ts=sys.argv[1]; x=pd.read_parquet(L.R/f"props_{ts}.parquet"); x=x[x.season==ts].reset_index(drop=True); f=(x.started==1)&(x.position!="GKP"); rng=np.random.default_rng(0)
print("(1) log-likelihood gain over the model alone, starters, scale from earlier blocks; whole-season block bootstrap interval")
for y,e,lr in (("goals_scored","e_goals","lr_g"),("assists","e_assists","lr_a")):
    z=x[f&x[lr].notna()&x[e].notna()]; r={}
    for w in (0,.1,.2,.3,.5,1.):
        z=z.assign(m=np.exp((1-w)*np.log(z[e].clip(lower=1e-3))+w*z[lr])); g=np.zeros(len(z)); 
        for b in range(2,8):
            tr,te=(z.blk<b).to_numpy(),(z.blk==b).to_numpy(); mu=z.m[te]*z[y][tr].sum()/z.m[tr].sum(); g[te]=z[y][te]*np.log(mu)-mu-gammaln(z[y][te]+1)
        r[w]=pd.Series(g,index=z.index)
    for w in list(r)[1:]:
        d=(r[w]-r[0]).groupby(z["round"]).sum(); d=d[d.index>6].to_numpy(); bt=d[rng.integers(0,len(d),(4000,len(d)))].sum(1); print(f"  {y:13s} market weight {w}: {d.sum():+.1f} nats ({np.percentile(bt,2.5):+.1f}, {np.percentile(bt,97.5):+.1f})")
print("(2) who starts: three-class log loss, outfield players with flags available")
o=x[x.has&(x.position!="GKP")].copy(); y=np.where(o.started==1,1,np.where(o.minutes>0,2,0)); own=(o.own>=.01).to_numpy(); tm=[o.fixture,o.was_home]
rel=o.lr_g-np.log(o.xp_start.clip(lower=.5)); F=pd.DataFrame({"pr":o.lr_g.notna().astype(float),"nb":o.nb_g.fillna(0),"nba":o.nb_a.fillna(0),"nbs":o.nb_g.fillna(0)/o.nb_g.groupby(tm).transform("max").clip(lower=1).fillna(1),"rel":(rel-rel.groupby(o.position).transform("mean")).fillna(0),"npos":o.lr_g.notna().astype(float).groupby([*tm,o.position]).transform("sum")})
for tag in ("nb_learn","full_learn"):
    P=o[[f"{tag}_{c}" for c in "nsu"]].clip(1e-6,1).to_numpy(); lo=pd.DataFrame({"a":np.log(P[:,1]/P[:,0]),"b":np.log(P[:,2]/P[:,0])},index=o.index); Q=P.copy(); C=P.copy(); live=(P[:,0]<.999); 
    for b in range(2,8):
        tr,te=(o.blk<b).to_numpy()&live,(o.blk==b).to_numpy()&live
        for K,Z in ((C,lo),(Q,pd.concat([lo,F,F.pr.to_frame("x")*0+(F.pr*lo.a).to_numpy()[:,None],],axis=1))): Z=Z.set_axis(range(Z.shape[1]),axis=1); K[te]=make_pipeline(StandardScaler(),LR(C=.3,max_iter=1000)).fit(Z[tr],y[tr]).predict_proba(Z[te])
    k=(o.blk>1).to_numpy(); l=lambda P_:-np.log(np.clip(P_[np.arange(len(y)),y],1e-6,1)); a,c,q=l(P),l(C),l(Q); d=pd.Series(q-c,index=o.index)[k]; g=d.groupby(o["round"][k]).agg(["sum","size"]).to_numpy(); i=rng.integers(0,len(g),(4000,len(g))); v=g[i,0].sum(1)/g[i,1].sum(1)
    print(f"  {tag}: as is {a[k].mean():.4f}, recalibrated {c[k].mean():.4f}, + prices {q[k].mean():.4f} | owned>=1%: {a[k&own].mean():.4f} {c[k&own].mean():.4f} {q[k&own].mean():.4f} | prices effect {d.mean():+.4f} ({np.percentile(v,2.5):+.4f}, {np.percentile(v,97.5):+.4f})")
    for j,c_ in enumerate("nsu"): o[f"{tag}P_{c_}"]=Q[:,j]
    o["E0"],o["E1"]=o[f"{tag}_s"]*o.xp_start+o[f"{tag}_u"]*o.xp_sub,Q[:,1]*o.xp_start+Q[:,2]*o.xp_sub; h=o[k].groupby(["season","round","element"],as_index=False).agg(E0=("E0","sum"),E1=("E1","sum"),total_points=("total_points","sum"),own=("own","first")); h=h[h.own>=.01]
    print("     points, owned>=1%, outfield: MSE",round(((h.E0-h.total_points)**2).mean(),4),"change with prices",np.round(L.boot(h,"E1","E0"),4))
