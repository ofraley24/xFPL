import pandas as pd, numpy as np, difflib, re, unicodedata, warnings
warnings.filterwarnings("ignore")
DIV={"EPL":"E0","La_liga":"SP1","Bundesliga":"D1","Serie_A":"I1","Ligue_1":"F1"}
fd=pd.read_pickle("fd_all.pkl")
fd=fd[fd.Div.isin(DIV.values())&(fd.date>="2014-07-01")].copy()
fd["d"]=fd.date.dt.normalize()
m=pd.read_pickle("/home/claude/draw/matches.pkl")
m=m[m.league.isin(DIV)&m.match_id.notna()].copy()
m["match_id"]=m.match_id.astype(int); m["Div"]=m.league.map(DIV); m["d"]=pd.to_datetime(m.date).dt.normalize()
def norm(s):
    s=unicodedata.normalize("NFKD",str(s)).encode("ascii","ignore").decode().lower()
    return re.sub(r"[^a-z0-9]+"," ",s).strip()
# pass 1: unique (div, date+-1, score)
rows=[]
for k in (0,-1,1):
    mm=m.copy(); mm["dj"]=mm.d+pd.Timedelta(days=k)
    j=mm.merge(fd,left_on=["Div","dj","home_goals","away_goals"],right_on=["Div","d","FTHG","FTAG"],suffixes=("","_fd"))
    j["dday"]=k; rows.append(j)
c=pd.concat(rows)
cnt=c.groupby("match_id").size()
uniq=c[c.match_id.isin(cnt[cnt==1].index)]
al=uniq.groupby(["league","home_team","HomeTeam"]).size().reset_index(name="n")
al2=uniq.groupby(["league","away_team","AwayTeam"]).size().reset_index(name="n")
tab=pd.concat([al.rename(columns={"home_team":"u","HomeTeam":"f"}),al2.rename(columns={"away_team":"u","AwayTeam":"f"})]).groupby(["league","u","f"]).n.sum().reset_index()
best=tab.sort_values("n",ascending=False).drop_duplicates(["league","u"])
alias={(r.league,r.u):r.f for r in best.itertuples()}
print("alias entries:",len(alias)); 
bad=[(k,v) for k,v in alias.items() if norm(k[1])[:4]!=norm(v)[:4]][:40]; print(bad)
# pass 2: all candidates, require alias team names agree
m["fh"]=[alias.get((l,t)) for l,t in zip(m.league,m.home_team)]
m["fa"]=[alias.get((l,t)) for l,t in zip(m.league,m.away_team)]
rows=[]
for k in (0,-1,1):
    mm=m.copy(); mm["dj"]=mm.d+pd.Timedelta(days=k)
    j=mm.merge(fd,left_on=["Div","dj","fh","fa"],right_on=["Div","d","HomeTeam","AwayTeam"],suffixes=("","_fd"))
    j["dday"]=k; rows.append(j)
j=pd.concat(rows).drop_duplicates("match_id")
j=j[(j.home_goals==j.FTHG)&(j.away_goals==j.FTAG)]
print("understat matches:",len(m),"matched:",len(j))
m["season"]=m.season.astype(int); j["season"]=j.season.astype(int)
print(j.groupby(["league","season"]).size().unstack(0))
j.to_pickle("fd_matched.pkl")
