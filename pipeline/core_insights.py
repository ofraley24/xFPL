"""FPL-Core-Insights (olbauday/FPL-Core-Insights: Opta event data via FotMob, keyed by FPL ids) rebuilt in
Understat's own raw API format, for EPL matches Understat has not published.

Why: Understat went offline in November 2026 ("We will come back soon" on every page, first seen
2026-11-03), which stopped every weekly refresh at step 2. The model reads Understat quantities only:
non-penalty shots, npxG, xA, penalty attempts, minutes, starter / substitute, and match npxG for the team
ratings. Core-Insights records the same shots (2025-26: shot counts per team-match agree to 0.2%, corr 0.999;
penalty counts identical in all 760 team-matches) with a different xG model, so its xG and xA are rescaled to
Understat's level with factors fitted on 2024-25 and checked on 2025-26 (analysis/33_core_insights_check.py,
docs/CORE_INSIGHTS_QC.md, data/interim/core_insights_scale.json).

Conventions copied from Understat: rosters list players with time >= 1; a penalty has xG 0.761168 (Opta:
0.7884); positions are Understat codes, 'Sub' for a substitute (starter / sub from FPL's own `starts`; a
starter takes his most recent Understat starting position, else GK / DC / MC / FW by FPL position);
coordinates X (0-1 towards the opponent's goal) and Y (0-1, mirrored from Core-Insights' y); own goals one row
each under the scorer's own side with xG 0 (added from FPL's own_goals where Core-Insights has no row). Not available, left blank: xGChain, xGBuildup
(not used by the live model), PPDA and deep completions (team table), Understat's pre-match forecast.

The repository carries no licence: like the ep_next archive (pipeline/11_fetch_ep_next_archive.py) it is read
for private research and its data is not redistributed.
"""
import io
import json
import subprocess
from math import exp, factorial
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
REPO = DATA / "raw" / "fpl_core_insights" / "repo"
URL = "https://github.com/olbauday/FPL-Core-Insights.git"
SCALE_FILE = DATA / "interim" / "core_insights_scale.json"
US_PEN_XG = 0.761168
SOURCE = "core_insights"

RESULT = {"goal": "Goal", "save": "SavedShot", "miss": "MissedShots", "block": "BlockedShot", "post": "ShotOnPost",
          "ownGoal": "OwnGoal"}
SITUATION = {"penalty": "Penalty", "corner": "FromCorner", "free-kick": "DirectFreekick", "set-piece": "SetPiece",
             "throw-in-set-piece": "SetPiece"}   # everything else (assisted, regular, fast-break) -> OpenPlay
BODY = {"right-foot": "RightFoot", "left-foot": "LeftFoot", "head": "Head", "other": "OtherBodyPart"}
DEFAULT_POS = {"GKP": "GK", "DEF": "DC", "MID": "MC", "FWD": "FW"}
POS_ORDER = {"GK": 1, "DR": 2, "DC": 3, "DL": 4, "DMR": 5, "DMC": 6, "DML": 7, "MR": 8, "MC": 9, "ML": 10,
             "AMR": 11, "AMC": 12, "AML": 13, "FWR": 14, "FW": 15, "FWL": 16, "Sub": 17}


# ------------------------------------------------------------------ repository access
def git(*args):
    return subprocess.run(["git", "-C", str(REPO), *args], check=True, capture_output=True, text=True).stdout


def update_repo():
    """Fetch the newest commit (blob-less clone; files are read with `git show`). Returns its sha."""
    if not (REPO / ".git").exists() and not (REPO / "HEAD").exists():
        REPO.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "-q", "--filter=blob:none", "--no-checkout", URL, str(REPO)], check=True)
    git("fetch", "-q", "--filter=blob:none", "origin")
    return git("rev-parse", "origin/HEAD" if git("branch", "-r").count("origin/HEAD") else "origin/main").strip()


def csv(sha, path):
    try:
        out = git("show", f"{sha}:{path}")
    except subprocess.CalledProcessError:
        return pd.DataFrame()
    return pd.read_csv(io.StringIO(out), low_memory=False) if out.strip() else pd.DataFrame()


def load_season(ci_season, sha, gws=range(1, 39)):
    """Premier League matches, shots and player-match stats of one season ('2025-2026'), all gameweek folders."""
    files = set(git("ls-tree", "-r", "--name-only", sha, f"data/{ci_season}/").splitlines())
    M, S, P = [], [], []
    for gw in gws:
        for kind, acc in (("matches", M), ("shots", S), ("playermatchstats", P)):
            for path in (f"data/{ci_season}/By Gameweek/GW{gw}/{kind}.csv", f"data/{ci_season}/{kind}/GW{gw}/{kind}.csv"):
                if path in files:
                    acc.append(csv(sha, path))
    M = pd.concat(M, ignore_index=True) if M else pd.DataFrame()
    if "tournament" in M:
        M = M[M.tournament.eq("prem")]
    M = M.drop_duplicates("match_id", keep="last")
    S = pd.concat(S, ignore_index=True).drop_duplicates(["match_id", "shot_index"], keep="last") if S else pd.DataFrame()
    P = pd.concat(P, ignore_index=True).drop_duplicates(["match_id", "player_id"], keep="last") if P else pd.DataFrame()
    S = S[S.match_id.isin(M.match_id)] if len(S) else S
    P = P[P.match_id.isin(M.match_id)] if len(P) else P
    teams = csv(sha, f"data/{ci_season}/teams.csv")
    if teams.empty:
        teams = csv(sha, f"data/{ci_season}/teams/teams.csv")
    M = M.assign(fpl_home=M.home_team.astype(int).map(teams.set_index("code").id),
                 fpl_away=M.away_team.astype(int).map(teams.set_index("code").id))
    return M.reset_index(drop=True), S.reset_index(drop=True), P.reset_index(drop=True)


def load_scale():
    s = json.loads(SCALE_FILE.read_text())
    return {"npxg": s["npxg"]["factor"], "xa": s["xa"]["factor"]}


# ------------------------------------------------------------------ conversion
def poisson_xpts(lh, la, n=11):
    ph = [exp(-lh) * lh ** k / factorial(k) for k in range(n)]
    pa = [exp(-la) * la ** k / factorial(k) for k in range(n)]
    w = sum(ph[i] * pa[j] for i in range(n) for j in range(n) if i > j)
    d = sum(ph[i] * pa[i] for i in range(n))
    return 3 * w + d, 3 * (1 - w - d) + d


# Stand-in from FPL's own player data, for a finished match Core-Insights has not detailed yet. FPL's xG and xA are Opta's, as
# Core-Insights' are; it has no shots, chances created or penalties scored, so those are estimated (fitted on 2025-26 by
# analysis/63_check_fpl_standin.py, which also checks the result against real fills).
FPL_SHOTS = (-0.1101, 0.0335, 0.0353, 0.8303)      # shots beyond the first, if xG > 0: 1, threat, sqrt(threat), xG
FPL_CHANCES = (0.0710, -0.4207)                    # chances created: creativity, xA
FPL_PEN = (0.802, -0.096, 1.953, 0.733)            # logit that a goal with xG >= 0.78 includes a penalty: 1, threat, xG, goals
OPTA_PEN_XG = 0.7884


def fpl_standin(fpl):
    """(shots, player rows) in Core-Insights' columns, for convert_match, from one fixture's rows of fpl_player_match.csv."""
    S, P = [], []
    for r in fpl[fpl.minutes > 0].itertuples():
        xg, xa, th, cr, goals = float(r.expected_goals), float(r.expected_assists), float(r.threat), float(r.creativity), int(r.goals_scored)
        z = FPL_PEN[0] + FPL_PEN[1] * th + FPL_PEN[2] * xg + FPL_PEN[3] * goals
        missed = int(r.penalties_missed)
        scored = int(goals > 0 and xg - OPTA_PEN_XG * missed >= .78 and z > 0)
        n = max(goals + missed, 1 + max(0, round(FPL_SHOTS[0] + FPL_SHOTS[1] * th + FPL_SHOTS[2] * th ** .5 + FPL_SHOTS[3] * xg)) if xg > 0 else 0)
        rest = max(0., xg - OPTA_PEN_XG * (scored + missed))
        n = max(n, scored + missed + (rest > .02))
        k = n - scored - missed
        kinds = [("goal", "penalty", OPTA_PEN_XG)] * scored + [("save", "penalty", OPTA_PEN_XG)] * missed
        kinds += [("goal" if i < goals - scored else "miss", "regular", rest / k) for i in range(k)]
        for out, sit, x in kinds:
            S.append({"player_id": int(r.element), "is_home": bool(r.was_home), "outcome": out, "situation": sit, "xg": x, "minute": 0,
                      "shot_index": len(S), "start_x": np.nan, "start_y": np.nan, "body_part": "other"})
        P.append({"player_id": int(r.element), "minutes_played": int(r.minutes), "assists": int(r.assists), "xa": xa,
                  "chances_created": max(0, round(FPL_CHANCES[0] * cr + FPL_CHANCES[1] * xa))})
    cols = ["player_id", "is_home", "outcome", "situation", "xg", "minute", "shot_index", "start_x", "start_y", "body_part"]
    return pd.DataFrame(S, columns=cols), pd.DataFrame(P)


def last_us_positions(pms):
    """us_player_id -> most recent Understat starting position (pms: player-match table, any seasons)."""
    s = pms[pms.position.ne("Sub")].sort_values(["season", "match_id"])
    return s.groupby("player_id").position.last().to_dict()


def sj_template(us_id, i, us_h, us_a, hg, ag, date):
    return {"id": str(900_000_000 + int(us_id) * 100 + i) if int(us_id) < 100_000 else f"{us_id}{i:03d}",
            "minute": "0", "result": "", "X": "", "Y": "", "xG": "0.0", "player": "", "player_id": "", "h_a": "",
            "situation": "OpenPlay", "season": "", "shotType": "OtherBodyPart", "match_id": str(us_id),
            "h_team": us_h["title"], "a_team": us_a["title"], "h_goals": str(hg), "a_goals": str(ag), "date": date,
            "player_assisted": "", "lastAction": "", "source": SOURCE}


def convert_match(us_id, us_h, us_a, date, cm, shots, pms, fpl, us_of_code, pos_of_us, name_of_us, scale):
    """One match in Understat's API shapes.
    us_id: Understat match id; us_h / us_a: {'id', 'title'} of the Understat teams; date: Understat datetime;
    cm: the Core-Insights match row; shots / pms: its shots and player-match rows; fpl: FPL player-match rows of
    the fixture (element, code, name, position, was_home, minutes, starts, goals_scored, own_goals, yellow_cards,
    red_cards, team_h_score, team_a_score). Returns (match entry, shots json, roster json, team history h, a)."""
    hg, ag = int(fpl.team_h_score.iloc[0]), int(fpl.team_a_score.iloc[0])
    code_of_el = dict(zip(fpl.element, fpl.code))
    side_of_el = {e: ("h" if h else "a") for e, h in zip(fpl.element, fpl.was_home)}
    us_pid = lambda code: int(us_of_code.get(code, 90_000_000 + int(code)))   # synthetic id for players new to Understat
    k = {"h": us_h, "a": us_a}

    name_of_el = dict(zip(fpl.element, fpl.name))
    # an own goal: outcome 'ownGoal', or a shot listed under the side the shooter does NOT play for (Core-Insights
    # often files an own goal as a 'goal' by the defender under the benefiting team)
    shots = shots.assign(og=shots.outcome.eq("ownGoal") | [
        pd.notna(e) and int(e) in side_of_el and side_of_el[int(e)] != ("h" if bool(h) else "a")
        for e, h in zip(shots.player_id, shots.is_home)])
    sj = {"h": [], "a": []}
    for i, s in enumerate(shots.sort_values(["minute", "shot_index"]).itertuples()):
        side = "h" if bool(s.is_home) else "a"
        el = int(s.player_id) if pd.notna(s.player_id) else None
        code = code_of_el.get(el)
        res = "OwnGoal" if s.og else RESULT.get(s.outcome, "MissedShots")
        if s.og and el in side_of_el:
            side = side_of_el[el]   # Understat: under the scorer's own side
        pen = s.situation == "penalty"
        xg = 0.0 if res == "OwnGoal" else US_PEN_XG if pen else min(float(s.xg) * scale["npxg"], 0.99)
        pid = us_pid(code) if code is not None else 0
        sj[side].append({
            "id": str(900_000_000 + int(us_id) * 100 + i) if int(us_id) < 100_000 else f"{us_id}{i:03d}",
            "minute": str(int(s.minute)), "result": res,
            "X": str(round(1 - float(s.start_x) / 100, 4)) if pd.notna(s.start_x) else "",
            "Y": str(round(1 - float(s.start_y) / 100, 4)) if pd.notna(s.start_y) else "",
            "xG": str(xg), "player": name_of_us.get(pid, name_of_el.get(el, "")), "player_id": str(pid), "h_a": side,
            "situation": SITUATION.get(s.situation, "OpenPlay"), "season": "", "shotType": BODY.get(s.body_part, "OtherBodyPart"),
            "match_id": str(us_id), "h_team": us_h["title"], "a_team": us_a["title"], "h_goals": str(hg), "a_goals": str(ag),
            "date": date, "player_assisted": "", "lastAction": "", "source": SOURCE})

    # own goals: Core-Insights rarely lists them as shots; Understat has one row per own goal, under the scorer
    # and his own side, xG 0. Missing ones are added from FPL's own_goals (minute unknown: 0)
    listed = shots[shots.og].player_id.value_counts().to_dict()
    for r in fpl[fpl.own_goals > 0].itertuples():
        side = "h" if r.was_home else "a"
        for j in range(int(r.own_goals) - int(listed.get(r.element, 0))):
            pid = us_pid(r.code)
            # Core-Insights sometimes files the own goal as a 'goal' with no player under the benefiting side
            # (e.g. Man City 3-3 Chelsea, 2026-12-12): convert that row rather than adding a second goal
            other = "a" if side == "h" else "h"
            anon = next((x for x in sj[other] if x["result"] == "Goal" and x["player_id"] == "0"), None)
            if anon is not None:
                sj[other].remove(anon)
                sj[side].append({**anon, "result": "OwnGoal", "xG": "0.0", "player": name_of_us.get(pid, r.name),
                                 "player_id": str(pid), "h_a": side})
                continue
            sj[side].append({**sj_template(us_id, len(sj["h"]) + len(sj["a"]), us_h, us_a, hg, ag, date),
                             "result": "OwnGoal", "player": name_of_us.get(pid, r.name), "player_id": str(pid), "h_a": side})

    shot_df = shots.assign(el=shots.player_id)
    by_el = {e: g for e, g in shot_df.groupby("el")}
    ci = pms.set_index("player_id")
    rj = {"h": {}, "a": {}}
    played = fpl[(fpl.minutes > 0) | fpl.element.isin(ci.index[ci.minutes_played.fillna(0) > 0])]
    for n, r in enumerate(played.sort_values(["was_home", "starts"], ascending=False).itertuples()):
        side = "h" if r.was_home else "a"
        pid = us_pid(r.code)
        c = ci.loc[r.element] if r.element in ci.index else None
        t = int(c.minutes_played) if c is not None and pd.notna(c.minutes_played) and c.minutes_played > 0 else int(r.minutes)
        if t < 1:
            continue
        g = by_el.get(r.element, pd.DataFrame(columns=shot_df.columns))
        g = g.loc[~g.og.astype(bool).to_numpy()]
        pen = g.situation.eq("penalty")
        xg = float(US_PEN_XG * pen.sum() + (g.xg[~pen] * scale["npxg"]).clip(upper=0.99).sum())
        start = bool(r.starts)
        pos = (pos_of_us.get(pid) or DEFAULT_POS[r.position]) if start else "Sub"
        val = lambda col, default=0: (c[col] if c is not None and col in c and pd.notna(c[col]) else default)
        rid = str(900_000_000 + int(us_id) * 100 + n) if int(us_id) < 100_000 else f"{us_id}{n:03d}"
        rj[side][rid] = {
            "id": rid, "goals": str(int(r.goals_scored)), "own_goals": str(int(r.own_goals)), "shots": str(len(g)),
            "xG": str(xg), "time": str(t), "player_id": str(pid), "team_id": k[side]["id"], "position": pos,
            "player": name_of_us.get(pid, r.name), "h_a": side, "yellow_card": str(int(r.yellow_cards)),
            "red_card": str(int(r.red_cards)), "roster_in": "0", "roster_out": "0",
            "key_passes": str(int(val("chances_created"))), "assists": str(int(val("assists"))),
            "xA": str(float(val("xa", 0.0)) * scale["xa"]), "xGChain": "", "xGBuildup": "",
            "positionOrder": str(POS_ORDER.get(pos, 17)), "source": SOURCE}

    xg_side = {s: sum(float(x["xG"]) for x in sj[s] if x["result"] != "OwnGoal") for s in "ha"}
    np_side = {s: sum(float(x["xG"]) for x in sj[s] if x["result"] != "OwnGoal" and x["situation"] != "Penalty") for s in "ha"}
    entry = {"id": str(us_id), "isResult": True, "h": us_h, "a": us_a, "goals": {"h": str(hg), "a": str(ag)},
             "xG": {"h": str(xg_side["h"]), "a": str(xg_side["a"])}, "datetime": date, "forecast": {}, "source": SOURCE}
    xp_h, xp_a = poisson_xpts(xg_side["h"], xg_side["a"])

    def hist(s, o, xp, gf, ga):
        res = "w" if gf > ga else "d" if gf == ga else "l"
        return {"h_a": s, "xG": xg_side[s], "xGA": xg_side[o], "npxG": np_side[s], "npxGA": np_side[o],
                "ppda": {"att": None, "def": None}, "ppda_allowed": {"att": None, "def": None}, "deep": None,
                "deep_allowed": None, "scored": gf, "missed": ga, "xpts": xp, "result": res, "date": date,
                "wins": int(res == "w"), "draws": int(res == "d"), "loses": int(res == "l"),
                "pts": 3 if res == "w" else 1 if res == "d" else 0, "npxGD": np_side[s] - np_side[o], "source": SOURCE}
    return entry, sj, rj, hist("h", "a", xp_h, hg, ag), hist("a", "h", xp_a, ag, hg)
