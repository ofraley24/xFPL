"""RESEARCH, after the fact. Lays only, across the round 2 tests: is it the model, or would any lay do? Seasons 2021-22 to 2024-25."""
import sys,io,contextlib; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent)); H=Path(__file__).parent
exec((H/"127_betfair_offers.py").read_text(encoding="utf8").split('if __name__=="__main__"')[0])
print("offers from 55 min, lays only"); Q={}
for n,c in (("model","mod"),("no model","none"),("model shuffled","shuf")): Q[c]=offers(col=c)[1].query("side==-1"); line(n,Q[c])
M=Q["mod"]; kk=K; j=M.merge(Q["none"][kk].assign(z=1),on=kk,how="left"); line("model's lays the control skips",j[j.z.isna()]); line("model's lays the control makes too",j[j.z.notna()]); j=Q["none"].merge(M[kk].assign(z=1),on=kk,how="left"); line("control's lays the model skips",j[j.z.isna()])
[line(f"model {k}",o) for k,o in M.groupby("season")]; [line(f"model, odds {k}",o) for k,o in M.groupby(pd.cut(M.odds,[1,3,5,8,12,1000]),observed=True)]; [line(f"wanting {n:.0%}",offers(need=n)[1].query("side==-1")) for n in (.01,.02,.05)]
print("first trade after the decision, 55 min, lays only"); [line(f"model, {k} ticks",run(55,k)[1].query("side==-1")) for k in (0,1,2,3)]; line("no model, 0 ticks",run(55,0,col="none")[1].query("side==-1")); line("model shuffled, 0 ticks",run(55,0,col="shuf")[1].query("side==-1"))
c=M.clv.mean(); s=M.net.std(); print(f"to show a true {c:+.1%} from results alone would need about {int((1.96*s/c)**2*2):,} bets; {len(M)/4:.0f} a season")
