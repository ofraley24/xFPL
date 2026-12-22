"""Training window for the v2 availability model (33's features and models, no team balance): 62_avail_window.py <season> <first scheme> <last scheme>"""
import sys; from pathlib import Path; H0=Path(__file__).parent; sys.path.insert(0,str(H0))
exec((H0/"33_avail_tune.py").read_text(encoding="utf8").replace("Path(__file__)","Path(%r)"%str(H0/"33_avail_tune.py")).split("p1=G(")[0])
f=(d.five_subs[tr]==1).to_numpy(); h=.5**(age/2.)
W={"all seasons equal (v2)":np.ones(tr.sum()),"half-life 2":h,"half-life 1":.5**age,"5-sub only":f*1.,"half-life 2, pre-5-sub x0.25":h*np.where(f,1,.25),"last season only":(age==0)*1.,"last 2 seasons":(age<=1)*1.}
Xt,yt,Xe=X2[tr],y[tr],X2[te]; r={}
for k in list(W)[int(sys.argv[2]):int(sys.argv[3])]:
    w=W[k]; i=np.flatnonzero(w>0); P=0
    for seed,it,lr,lv,ms,l2 in ((1,220,.05,16,200,5),(2,350,.035,10,300,10),(3,250,.05,8,400,20)): P=P+H(max_iter=it,learning_rate=lr,max_leaf_nodes=lv,min_samples_leaf=ms,l2_regularization=l2,random_state=seed,max_bins=128).fit(Xt.iloc[i],yt[i],sample_weight=w[i]).predict_proba(Xe)/3
    r[k]=[ll(P),P[:,1].sum()/(y[te]==1).sum(),P[:,2].sum()/(y[te]==2).sum()]
pd.DataFrame(r,index=["ll","start pred/act","sub pred/act"]).T.to_json(L.R/f"availwin_{ts}_{sys.argv[2]}.json")
