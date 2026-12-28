"""RESEARCH. Inputs for the match-event sub-models (docs/SUBMODELS_PLAN.md): team-match volumes and player corner histories. -> data/research/sub_team.parquet, sub_player.parquet. No 2026-27."""
import sys; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent))
import lib_player as L, lib_team as T, numpy as np, pandas as pd
US, ODDS, HIST = L.ROOT/"data/understat_clean", L.ROOT/"data/external/odds/football-data", L.ROOT/"data/external/football-data-history"
LG = ["EPL", "La_liga", "Bundesliga", "Serie_A", "Ligue_1", "RFPL"]
rd = lambda k, c: pd.concat([pd.read_csv(US/f"{g}_{k}.csv", usecols=c, low_memory=False).assign(league=g) for g in LG], ignore_index=True)

# ---- team-match volumes
m = T.matches().reset_index(drop=True); m["mid"] = np.arange(len(m))
fd = []
for y in range(14, 26):
    f = (HIST if y < 16 else ODDS)/f"E0_{y}{y+1}.csv"
    x = pd.read_csv(f, encoding="latin-1").dropna(subset=["HomeTeam"]); x["season"] = f"20{y}-{y+1}"
    fd.append(x[["season", "HomeTeam", "AwayTeam", "Referee", "HS", "AS", "HST", "AST", "HF", "AF", "HC", "AC", "HY", "AY", "HR", "AR"]])
fd = pd.concat(fd); fd["home_team"], fd["away_team"] = fd.HomeTeam.replace(T.NAME), fd.AwayTeam.replace(T.NAME)
m = m.merge(fd.drop(columns=["HomeTeam", "AwayTeam"]), on=["season", "home_team", "away_team"], how="left", validate="1:1")
print("football-data missing", int(m.HC.isna().sum()), "referee missing", int(m.Referee.isna().sum()))
s = rd("shots", ["season", "match_id", "minute", "result", "xG", "player_id", "h_a", "situation", "player_assisted", "h_team", "a_team"])
s = s[(s.season <= 2025) & (s.result != "OwnGoal")].copy()
s["goal"] = (s.result == "Goal").astype(float)
K = {"cor": s.situation == "FromCorner", "sp": s.situation == "SetPiece", "dfk": s.situation == "DirectFreekick", "op": s.situation == "OpenPlay", "pen": s.situation == "Penalty"}
for k, v in K.items(): s[f"x_{k}"], s[f"n_{k}"], s[f"g_{k}"] = s.xG*v, v.astype(float), s.goal*v
C = [f"{a}_{k}" for k in K for a in "xng"]
e = s[s.league == "EPL"]; e = e.assign(ss=[f"{y}-{(y+1)%100:02d}" for y in e.season])
t = e.groupby(["ss", "h_team", "a_team", "h_a"])[C].sum().unstack("h_a").fillna(0); t.columns = [f"{'home' if b=='h' else 'away'}_{a}" for a, b in t.columns]
m = m.merge(t.reset_index().rename(columns={"ss": "season", "h_team": "home_team", "a_team": "away_team"}), on=["season", "home_team", "away_team"], how="left", validate="1:1")
print("shots missing", int(m.home_x_cor.isna().sum()))

# ---- player histories: every league, strictly before the gameweek
p = rd("player_match_stats", ["match_id", "player_id", "player", "h_a", "time", "xA"])
mt = rd("matches", ["match_id", "date", "isResult"]); mt = mt[mt.isResult == True].drop_duplicates("match_id"); mt["date"] = pd.to_datetime(mt.date)   # noqa: E712
p = p.merge(mt[["match_id", "date"]], on="match_id"); p = p[p.date < "2026-07-01"].drop_duplicates(["match_id", "player_id"])
own = s.groupby(["match_id", "player_id"])[C].sum()
nm = p.drop_duplicates(["match_id", "h_a", "player"])[["match_id", "h_a", "player", "player_id"]].rename(columns={"player": "player_assisted", "player_id": "aid"})
a = s[s.player_assisted.notna()].merge(nm, on=["match_id", "h_a", "player_assisted"], how="left"); print("assister matched", a.aid.notna().mean().round(4))
AC = ["x_cor", "g_cor", "n_cor", "x_sp", "g_sp", "x_op", "g_op"]
asst = a.dropna(subset=["aid"]).groupby(["match_id", "aid"])[AC].sum().add_prefix("a_"); asst.index.names = ["match_id", "player_id"]
tm = s.groupby(["match_id", "h_a"])[["x_cor", "n_cor", "x_op", "x_sp", "x_dfk"]].sum().add_prefix("t_")
p = p.merge(own.reset_index(), on=["match_id", "player_id"], how="left").merge(asst.reset_index(), on=["match_id", "player_id"], how="left").merge(tm.reset_index(), on=["match_id", "h_a"], how="left")
p = p.fillna({c: 0. for c in p if c not in ("player", "h_a", "date")})
for c in tm: p[c] *= p.time/90
H = C+["a_"+c for c in AC]+list(tm)+["time"]
p = p.sort_values(["player_id", "date", "match_id"]).reset_index(drop=True)
day = ((p.date-pd.Timestamp("2010-01-01")).dt.total_seconds()/86400).to_numpy()
B1 = L.mod("b1", "analysis/01_build_scorer_assist_dataset.py")
pre, _, _ = B1.decayed_pre(p.player_id.to_numpy(np.int64), day, p[H].to_numpy(float), 540.)
P = pd.concat([p[["match_id", "player_id"]+["g_cor", "a_g_cor"]].rename(columns={"g_cor": "y_g_cor", "a_g_cor": "y_a_cor"}), pd.DataFrame(pre, columns=["h_"+c for c in H])], axis=1)
cw = pd.read_csv(L.ROOT/"data/crosswalk/player_match_crosswalk.csv", usecols=["season", "fixture", "element", "us_match_id", "us_player_id"]); cw = cw[cw.season <= "2025-26"].dropna()
d = L.master("2025-26")[L.KEY+["round", "code", "kickoff_time"]].merge(cw, on=L.KEY).merge(P, left_on=["us_match_id", "us_player_id"], right_on=["match_id", "player_id"], how="inner")
d = d.sort_values(["code", "kickoff_time"]); hc = [c for c in d if c.startswith("h_")]
d[hc] = d.groupby(["code", "season", "round"])[hc].transform("first")      # double gameweek: state at the deadline
d[L.KEY+["y_g_cor", "y_a_cor"]+hc].to_parquet(L.R/"sub_player.parquet", index=False); print(len(d), "player rows", d.groupby("season").size().to_dict())

# ---- team defensive volumes from player counts (today's definitions), outfield players
h = pd.read_parquet(L.ROOT/"data/models_v2/dc_history.parquet")
q = pd.read_parquet(L.S/"fpl_pm.parquet", columns=L.KEY+["minutes", "was_home", "position", "kickoff_time", "clearances_blocks_interceptions", "tackles", "recoveries"]).drop_duplicates(L.KEY)
q["was_home"] = q.was_home.astype(str).eq("True"); q = q[q.minutes > 0].merge(h, on=L.KEY, how="left", suffixes=("_f", ""))
new = q.season >= "2025-26"; q["cbi"] = np.where(new, q.clearances_blocks_interceptions, q.cbi); q["tk"] = np.where(new, q.tackles_f, q.tackles); q["rc"] = np.where(new, q.recoveries_f, q.recoveries)
q = q[q.position != "GKP"]; q["okc"], q["okr"] = q.cbi.notna() & q.tk.notna(), q.rc.notna()
g = q.groupby(["season", "fixture", "was_home"]).agg(cbi=("cbi", "sum"), tk=("tk", "sum"), rc=("rc", "sum"), okc=("okc", "mean"), okr=("okr", "mean")).reset_index()
for c, k in (("cbi", "okc"), ("tk", "okc"), ("rc", "okr")): g[c] = np.where(g[k] > .85, g[c]/g[k].clip(.5), np.nan)
g["side"] = np.where(g.was_home, "home", "away"); g = g.pivot(index=["season", "fixture"], columns="side", values=["cbi", "tk", "rc"]); g.columns = [f"{b}_{a}" for a, b in g.columns]
m = m.merge(g.reset_index(), on=["season", "fixture"], how="left")
print(m.groupby("season")[["HC", "HST", "home_x_cor", "home_cbi", "home_tk", "home_rc"]].agg(["mean", lambda x: x.notna().mean()]).round(2).to_string())
m.to_parquet(L.R/"sub_team.parquet", index=False)
