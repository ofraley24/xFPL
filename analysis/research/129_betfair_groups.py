"""RESEARCH. Betfair study: do odds bands or player types matter? (rule in docs/BETFAIR_PLAN.md). Bets of 124, seasons 2021-22 to 2024-25."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent)); exec((Path(__file__).parent/"124_betfair_early.py").read_text(encoding="utf8").split("z,M,w=")[0])
def groups(o):
    o=o.copy(); o["pen share"]=np.where(o.penP/o.M.clip(1e-6)>.1,"penalty taker","other"); sh=o.M/o.lam_pre
    o["odds band"]=pd.cut(o.pt,[1,2.5,3.5,5,8,1000],labels=["under 2.5","2.5-3.5","3.5-5","5-8","over 8"]).astype(str); o["team goals"]=pd.cut(o.lam_pre,[0,1.1,1.6,2.1,9],labels=["under 1.1","1.1-1.6","1.6-2.1","over 2.1"]).astype(str)
    o["share of team goals"]=pd.cut(sh,[-1,.08,.16,.25,2],labels=["under 8%","8-16%","16-25%","over 25%"]).astype(str); o["venue"]=np.where(o.home,"home","away"); o["disagreement"]=pd.cut((P(o.M)*o.pt-1).abs(),[-1,.1,.2,.35,99],labels=["under 10%","10-20%","20-35%","over 35%"]).astype(str); return o
GR=["odds band","position","pen share","team goals","venue","share of team goals","disagreement"]
for k in (1,2):
    o=groups(run(55,k)[1])
    for sd,n in ((-1,"LAYS"),(1,"BACKS")):
        b=o[o.side==sd]; print(f"\n{n}, {k} tick(s)"); line("all",b)
        for c in GR: [line(f"{c}: {v}",q) for v,q in b.groupby(c)]
    b=o[o.side==-1]; print(f"\nchoosing groups on three seasons, scoring the fourth, lays, {k} tick(s)")
    for c in GR+[("odds band","position")]:
        kk=b[c] if isinstance(c,str) else b[c[0]]+" "+b[c[1]]; out=[]; best=[]
        for s in np.unique(b.season):
            tr,te=b.season!=s,b.season==s; g=b[tr].groupby(kk[tr]).clv.agg(["mean","size"]); g=g[g["size"]>=40]; out.append(b[te&kk.isin(g.index[g["mean"]>0])]); best.append(b[te&(kk==g["mean"].idxmax())])
        line(f"{c if isinstance(c,str) else ' x '.join(c)}: groups above zero",pd.concat(out)); line("   only the best group",pd.concat(best))
