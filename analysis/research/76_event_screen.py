"""Do Opta event counts (FBref 2017-24), fine positions, market values and ages add to v2's goal / assist / conceded models? Out-of-sample log-likelihood, starters."""
import sys; from pathlib import Path; sys.path.insert(0,str(Path(__file__).parent))
import lib_player as L, numpy as np, pandas as pd
from joblib import Parallel, delayed; from scipy.special import gammaln
B1=L.mod("b1","analysis/01_build_scorer_assist_dataset.py"); f=L.R/"event_features.parquet"
if not f.exists():
    W=L.ROOT/"data/raw/worldfootballr"; rd=lambda k,c:pd.read_csv(W/f"ENG_M_1st_{k}_player_advanced_match_stats.csv",usecols=["Match_Date","Player_Href"]+c,low_memory=False).drop_duplicates(["Match_Date","Player_Href"])
    x=rd("passing",["KP","PPA","CrsPA","xA","xAG","Final_Third"]).merge(rd("passing_types",["CK_Pass_Types","FK_Pass_Types","TB_Pass_Types","Crs_Pass_Types"]),on=["Match_Date","Player_Href"],how="outer").merge(rd("possession",["Att Pen_Touches","Att 3rd_Touches","CPA_Carries","PrgR_Receiving","Succ_Take_Ons"]),on=["Match_Date","Player_Href"],how="outer")
    E=[c for c in x if c not in ("Match_Date","Player_Href")]; print({c:int(x[c].notna().sum()) for c in E}); x["Match_Date"]=pd.to_datetime(x.Match_Date)
    k=pd.read_parquet(L.R/"dc_fbref.parquet",columns=L.KEY+["Player_Href","kickoff_time"]); k["Match_Date"]=pd.to_datetime(k.kickoff_time,utc=True).dt.tz_convert("Europe/London").dt.tz_localize(None).dt.normalize()
    k=k.merge(x,on=["Match_Date","Player_Href"],how="left"); print("joined share",k.groupby("season")["KP"].apply(lambda s:s.notna().mean()).round(3).to_dict())
    d=L.master("2025-26")[L.KEY+["round","code","kickoff_time","was_home","minutes"]].merge(k[L.KEY+E].drop_duplicates(L.KEY),on=L.KEY,how="left").sort_values(["code","kickoff_time","fixture"]).reset_index(drop=True)
    C={}; m=d.minutes.to_numpy(float); tm=[d.season,d.fixture,d.was_home]
    for c in E: h=d[c].notna().to_numpy(); C["e_"+c]=d[c].fillna(0).to_numpy(float); C["m_"+c]=np.where(h,m,0); C["t_"+c]=d[c].fillna(0).groupby(tm).transform("sum").to_numpy()*np.where(h,m,0)/90
    day=((d.kickoff_time-pd.Timestamp("2010-01-01")).dt.total_seconds()/86400).to_numpy(); pre,_,_=B1.decayed_pre(d.code.to_numpy(np.int64),day,np.column_stack(list(C.values())),365.); g=d.groupby(["code","season","round"],sort=False); later=(g.cumcount()>0).to_numpy(); fac=.5**((d.kickoff_time-g.kickoff_time.transform("first")).dt.total_seconds()/86400/365)
    o=d[L.KEY].copy()
    for j,c in enumerate(C): s=pd.Series(pre[:,j]); o[c]=np.where(later,s.groupby([d.code,d.season,d["round"]]).transform("first")*fac,s)
    o.to_parquet(f,index=False)
V=L.mod("v2","analysis/48_xp_model_v2.py")
def one(ts):
    d=pd.read_parquet(L.R/"apps.parquet",filters=[("season","<=",ts)]).reset_index(drop=True); d=V.set_team_rates(d,True); d=d[d.season>="2018-19"].reset_index(drop=True)   # one season of event history
    ev=pd.read_parquet(f); T=pd.read_parquet(L.R/"tm_features.parquet",columns=L.KEY+["fp","sp","t_lmv","t_age","t_mvshare","t_dmv"]); d=d.merge(ev,on=L.KEY,how="left").merge(T,on=L.KEY,how="left"); tr=d.season<ts
    d=d.assign(sub=1.-d.started,sub_lm=(1.-d.started)*np.log(d.e)); pri=V.priors(d[tr]); km=V.X13.estimate_k_full(pd.read_parquet(L.R/"split_half.parquet"),int(ts[:4])-1); F,_=V.features(d,pri,km); A=pd.concat([d,F],axis=1); A=A.loc[:,~A.columns.duplicated()]
    def sh(c,k0=60,share=True):
        n,q=A["e_"+c].fillna(0),A[("t_" if share else "m_")+c].fillna(0)/(1 if share else 90); p=(n[tr].groupby(A.position[tr]).sum()/q[tr].groupby(A.position[tr]).sum().clip(lower=1e-9)); kk=k0*q[tr&(A.started==1)].median()/20; return np.log(np.clip((n+A.position.map(p).astype(float)*kk)/(q+kk),1e-5,None))
    N={}
    for c in [c[2:] for c in ev if c.startswith("e_")]: N[c]=sh(c)
    for p in ("CB","FB","DM","CM","AM","W","CF"): N["pos_"+p]=(A.fp==p).astype(float)
    N["mv"]=A.t_lmv.fillna(A.t_lmv.median()); N["mvsh"]=np.log(A.t_mvshare.fillna(.3)+.02); N["dmv"]=A.t_dmv.fillna(0); N["age"]=A.t_age.fillna(26)-26; N["age2"]=N["age"]**2; A=pd.concat([A,pd.DataFrame(N).add_prefix("n_")],axis=1)
    P=["n_pos_"+p for p in ("FB","DM","CM","AM","W","CF")]; ex={"goal_open":{"box touches":["n_Att Pen_Touches"],"final third":["n_Att 3rd_Touches"],"carries box":["n_CPA_Carries"],"dribbles":["n_Succ_Take_Ons"],"prog rec":["n_PrgR_Receiving"],"fine pos":P,"value":["n_mv","n_mvsh"],"value trend":["n_dmv"],"age":["n_age","n_age2"],"events all":["n_Att Pen_Touches","n_CPA_Carries","n_PrgR_Receiving"],"events+pos+value":["n_Att Pen_Touches","n_CPA_Carries","n_PrgR_Receiving"]+P+["n_mv","n_mvsh"]},
     "assist":{"xAG":["n_xAG"],"xA":["n_xA"],"KP":["n_KP"],"PPA":["n_PPA"],"through balls":["n_TB_Pass_Types"],"corners":["n_CK_Pass_Types"],"free kicks":["n_FK_Pass_Types"],"crosses":["n_Crs_Pass_Types","n_CrsPA"],"fine pos":P,"value":["n_mv","n_mvsh"],"age":["n_age","n_age2"],"events all":["n_xAG","n_xA","n_KP","n_PPA","n_CK_Pass_Types"],"events+pos+value":["n_xAG","n_xA","n_KP","n_PPA","n_CK_Pass_Types"]+P+["n_mv","n_mvsh"]}}
    out=[]
    for k,E in ex.items():
        s=V.specs(V.Cfg())[k]; te=A[(A.season==ts)&(A.started==1)&(A.position!="GKP")]; y=te[s["y"]].to_numpy(float); b0=None
        for nm,add in {"base":[],**E}.items():
            q={**s,"x":s["x"]+add}; r=V.fit_glm(A[tr&A[s["y"]].notna()],q); X=te.assign(const=1.,log_minutes=np.log(te.e))[r["names"]].to_numpy(float); mu=np.exp(X@r["beta"])*te.e.to_numpy(); ll=(y*np.log(mu)-mu-gammaln(y+1)).sum(); b0=ll if nm=="base" else b0; out.append((k,nm,ts,ll-b0,len(y)))
    return out
if __name__=="__main__":
    r=pd.DataFrame(sum(map(one,L.DEV[1:]),[]),columns=["comp","add","ts","dll","n"]); t=r.pivot_table(index=["comp","add"],columns="ts",values="dll"); t["total"]=t.sum(axis=1); t["seasons+"]=(t[L.DEV[1:]]>0).sum(axis=1); print("log-likelihood gain in nats over v2 (starters)"); print(t.round(1).to_string())
