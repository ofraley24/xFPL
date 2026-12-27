"""RESEARCH. Step 2, adjustment C of docs/BETFAIR_PLAN.md: team goals from Betfair at 30 minutes (support: closing odds)."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent)); from betfair_lib import *; import lib_team as T
x=rates(); z=price(x[x.season=="2024-25"].reset_index(drop=True))
print("player goals, log-likelihood"); compare(z,"g_bf30","g_pre","C minus B, 2024-25, all starters"); compare(z[z.p30.notna()].reset_index(drop=True),"g_bf30","g_pre","C minus B, 2024-25, priced"); compare(z,"g_close","g_pre","closing minus B, 2024-25"); compare(x,"g_close","g_pre","support: closing minus B, five seasons")
print(); [blend(z,g,n) for g,n in (("g_pre","B"),("g_bf30","C"),("g_close","closing"))]
m=T.matches(); m=m[m.season.isin(SE)&m.fixture.notna()].astype({"fixture":int}); b=pd.read_parquet(B/"match_prices.parquet"); b=b[(b.season=="2024-25")&(b.cut==30)]; m=m.merge(b[["season","fixture","lam_h","lam_a"]],on=["season","fixture"],how="left"); PL=lambda g,l:g*np.log(l)-l
print("\nteam goals: actual / expected, and Poisson log-likelihood against the pre-deadline odds")
for n,h,a,w in (("pre","pre_h","pre_a",m),("closing","close_h","close_a",m),("pre 2024-25","pre_h","pre_a",m[m.season=="2024-25"]),("Betfair 30 min 2024-25","lam_h","lam_a",m[m.season=="2024-25"])):
    g=w.hg.sum()+w.ag.sum(); e=w[h].sum()+w[a].sum(); d=(PL(w.hg,w[h])+PL(w.ag,w[a])-PL(w.hg,w.pre_h)-PL(w.ag,w.pre_a)).to_numpy(); print(f"  {n:24s} {g/e:.3f} (se {g**.5/e:.3f})  {F(ci(d,w.season+w['round'].astype(int).astype(str)))}")
mv=np.log(z.lam_bf30/z.lam_pre).abs(); print("\nteam goals moved from pre-deadline to 30 min: median |log| %.3f, 90th %.3f"%tuple(mv.quantile([.5,.9]))); big=(mv>.10); compare(z[big].reset_index(drop=True),"g_bf30","g_pre","C minus B where the move is over 10%")
print("starters: actual / expected goals, five seasons, closing",round(x.goals_scored.sum()/x.g_close.sum(),3),"2024-25 C",round(z.goals_scored.sum()/z.g_bf30.sum(),3))
