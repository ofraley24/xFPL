"""RESEARCH. Betfair study: return by size of the expected edge, lays at 2.5 or more after the line-ups (owner's question, 2026-12-27). Seasons 2021-22 to 2024-25."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent)); src=(Path(__file__).parent/"124_betfair_early.py").read_text(encoding="utf8").split("z,M,w=")[0].replace("D(z.f,q,q9-q,ag,z.f*ag,q*ag)","D(z.f,q)"); exec(src)
x["mod"]=lg(P(x.S*x.lam_pre/x.lam))                       # the paper test's model: adjustment S, model and price only
for k in (2,1):
    o=run(55,k,thr=-9)[1]; i=near(o.pt); lay=LAD[np.minimum(i+k,len(LAD)-1)]
    n=run(55,k,thr=-9)[0]; assert (o.exp>-9).all()
    # every starter as a lay: redo price, edge and return for the lay side
    z=n[n.pn.notna()&(n.pt>=2.5)].copy(); q=lg(1/z.pt.to_numpy()); c=lg(1/z.p0.to_numpy()); y=z.y.to_numpy(); fair=np.empty(len(z)); cl=np.empty(len(z))
    full=n; fq,fc,fy=lg(1/full.pt.to_numpy()),lg(1/full.p0.to_numpy()),full.y.to_numpy(); X=D(full["mod"],fq)
    for s_ in np.unique(full.season):
        t_=(full.season!=s_).to_numpy(); j=(z.season==s_).to_numpy(); b=np.linalg.lstsq(X[t_],fc[t_],rcond=None)[0]; w=fit(D(fc[t_]),fy[t_]); fair[j]=sg(D(D(z["mod"][j],q[j])@b)@w); cl[j]=sg(D(c[j])@w)
    dl=LAD[np.minimum(near(z.pt)+k,len(LAD)-1)]; z["odds"]=LAD[np.minimum(near(z.pn)+k,len(LAD)-1)]; z["edge"]=ev(fair,dl,-1); z["raw"]=ev(sg(z["mod"].to_numpy()),dl,-1); z["clv"]=ev(cl,z.odds.to_numpy(),-1); z["net"]=np.where(y==1,-1.,.98/(z.odds-1))
    print(f"\n{k} tick(s) worse; commission taken bet by bet"); 
    for name,col,cut in (("edge after blending with the price","edge",[-9,0,.01,.02,.03,.04,.05,.06,.08,9]),("raw model edge","raw",[-9,0,.03,.06,.09,.12,.2,9])):
        print(name); [line(f"  {a:.0%} to {b:.0%}" if a>-9 and b<9 else f"  under {b:.0%}" if a==-9 else f"  over {a:.0%}",z[(z[col]>=a)&(z[col]<b)]) for a,b in zip(cut,cut[1:])]
    e=z[(z.edge>=.03)&(z.edge<.06)]; h=z[z.edge>=.06]; line("RULE edge 3-6%",e); line("     edge over 6%",h); line("     edge 3% and up",z[z.edge>=.03]); [line(f"     3-6%, {s_}",g) for s_,g in e.groupby("season")]
    print("  raw model edge of the 3-6% bets: median",f"{e.raw.median():.1%}","; of those over 6%",f"{h.raw.median():.1%}"); print("  blended edge of bets with raw edge 3-6%: median",f"{z[(z.raw>=.03)&(z.raw<.06)].edge.median():.1%}")
print("\nraw model edge 3-6%, both sides, any odds, 2 ticks; and against big edges, by season")
z=run(55,2)[0]; z=z[z.pn.notna()].copy(); fc=lg(1/z.p0.to_numpy()); cl=np.empty(len(z)); y=z.y.to_numpy(); pm=sg(z["mod"].to_numpy())
for s_ in np.unique(z.season): j=(z.season==s_).to_numpy(); cl[j]=sg(D(fc[j])@fit(D(fc[~j]),y[~j]))
for sd,n in ((-1,"lay"),(1,"back")):
    g=lambda p:LAD[np.clip(near(p)-sd*2,0,len(LAD)-1)]; a=z.copy(); a["raw"]=ev(pm,g(z.pt),sd); a["odds"]=g(z.pn); a["clv"]=ev(cl,a.odds.to_numpy(),sd); a["net"]=np.where(sd==1,np.where(y==1,.98*(a.odds-1),-1.),np.where(y==1,-1.,.98/(a.odds-1)))
    for u,v,m in ((.03,.06,"3-6%"),(.06,9,"over 6%")):
        for lo,hi in ((1,2.5),(2.5,5),(5,1001)): line(f"{n} {m}, odds {lo}-{hi}",a[(a.raw>=u)&(a.raw<v)&(a.pt>=lo)&(a.pt<hi)])
    if sd==-1:
        for u,v,m in ((.03,.06,"3-6%"),(.06,9,"over 6%")): [line(f"lay 2.5+, {m}, {s_}",q) for s_,q in a[(a.raw>=u)&(a.raw<v)&(a.pt>=2.5)].groupby("season")]
        line("every starter laid, 2.5+",a[a.pt>=2.5])
print("\nlays 2.5+, bands compared (owner's choice: 3-9%)")
for k in (1,2,3):
    g=lambda p:LAD[np.clip(near(p)+k,0,len(LAD)-1)]; kk=(z.pt>=2.5).to_numpy(); a=z[kk].copy(); a["raw"]=ev(pm[kk],g(a.pt),-1); a["odds"]=g(a.pn); a["clv"]=ev(cl[kk],a.odds.to_numpy(),-1); a["net"]=np.where(a.y==1,-1.,.98/(a.odds-1)); print(f" {k} tick(s) worse")
    for u,v in ((.03,.06),(.06,.09),(.03,.09),(.09,9)):
        b=a[(a.raw>=u)&(a.raw<v)]; line(f"{u:.0%}-{v:.0%}" if v<1 else f"over {u:.0%}",b); print(f"      units a season at closing price {b.clv.sum()/4:+.1f}")
        if k==2 and (u,v)==(.03,.09): [line(f"   {s_}",q) for s_,q in b.groupby("season")]; [line(f"   odds {lo}-{hi}",b[(b.pt>=lo)&(b.pt<hi)]) for lo,hi in ((2.5,3.5),(3.5,5),(5,8),(8,1001))]
