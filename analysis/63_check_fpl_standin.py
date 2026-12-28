#!/usr/bin/env python3
"""By hand. How close the FPL stand-in for a match without shot data (pipeline/core_insights.py fpl_standin) is to the real fill.

    python analysis/63_check_fpl_standin.py [2026-27]     # every finished match of the season with real Core-Insights shots, both ways (about a minute)
    python analysis/63_check_fpl_standin.py --fit         # the constants, from 2025-26

Reads the local Core-Insights clone and the FPL tables; writes nothing.
"""
import io
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
import core_insights as CI  # noqa: E402


def load(season):
    """Core-Insights matches (with the FPL fixture), shots and player rows, and FPL's rows."""
    sha, ci = CI.git("rev-parse", "origin/HEAD").strip(), f"{season[:4]}-20{season[-2:]}"
    files = [x for x in CI.git("ls-tree", "-r", "--name-only", sha, f"data/{ci}/").splitlines() if re.fullmatch(rf"data/{ci}/(By Gameweek/GW\d+/(matches|shots|playermatchstats)|(matches|shots|playermatchstats)/GW\d+/\3|teams|teams/teams)\.csv", x)]
    # one git process for all files: `git show` per file takes minutes. Only the files load_season reads: git downloads the others one by one
    raw = subprocess.run(["git", "-C", str(CI.REPO), "cat-file", "--batch"], input="".join(f"{sha}:{x}\n" for x in files).encode(), capture_output=True, check=True).stdout
    got, at = {}, 0
    for x in files:
        end = raw.index(b"\n", at)
        n = int(raw[at:end].split()[-1])
        got[x], at = raw[end + 1:end + 1 + n], end + 2 + n
    CI.csv = lambda _, path: pd.read_csv(io.BytesIO(got[path]), low_memory=False) if got.get(path, b"").strip() else pd.DataFrame()
    M, S, P = CI.load_season(ci, sha)
    M = M[M.finished.astype(str).str.lower().eq("true")].drop_duplicates("match_id", keep="last")
    f = pd.read_csv(ROOT / "data" / "fpl" / "fpl_player_match.csv", low_memory=False)
    f = f[(f.season == season) & f.fixture_finished.astype(bool)]
    # opponent of the home rows = away team, and the reverse
    a, h = (f[f.was_home.astype(bool) == w].groupby("fixture").opponent_team.agg(lambda v: v.mode()[0]) for w in (True, False))
    fx = pd.DataFrame({"fpl_home": h, "fpl_away": a}).reset_index()
    return M.merge(fx, on=["fpl_home", "fpl_away"]), S.drop_duplicates(["match_id", "shot_index"], keep="last"), P.drop_duplicates(["match_id", "player_id"], keep="last"), f


def check(season):
    M, S, P, f = load(season)
    scale, team, player, skipped = CI.load_scale(), [], [], 0
    for m in M.itertuples():
        q, s = f[f.fixture == m.fixture], S[S.match_id == m.match_id]
        args = lambda s_, p_: CI.convert_match(1, {"id": "1", "title": "H"}, {"id": "2", "title": "A"}, "2026-01-01 15:00:00", None, s_, p_, q, {}, {}, {}, scale)
        real, new = args(s, P[P.match_id == m.match_id]), args(*CI.fpl_standin(q))
        n = lambda r: sum(x["result"] in ("Goal", "OwnGoal") for z in r[1].values() for x in z)
        goals = int(q.team_h_score.iloc[0] + q.team_a_score.iloc[0])
        assert n(new) == goals, f"fixture {m.fixture}: stand-in has {n(new)} of {goals} goals"
        if s.empty or n(real) != goals:
            skipped += 1
            continue
        for i, side in ((3, "h"), (4, "a")):
            team.append({"fixture": m.fixture, **{f"{c}_{k}": r[i][c] for k, r in (("real", real), ("new", new)) for c in ("xG", "npxG")},
                         **{f"shots_{k}": len(r[1][side]) for k, r in (("real", real), ("new", new))}, "pen_real": real[i]["xG"] - real[i]["npxG"], "pen_new": new[i]["xG"] - new[i]["npxG"]})
        R, N = ({x["player_id"]: x for z in r[2].values() for x in z.values()} for r in (real, new))
        player += [{"fixture": m.fixture, **{f"{c}_{k}": float(r[p][c]) for k, r in (("real", R), ("new", N)) for c in ("xG", "xA", "shots", "key_passes", "time", "assists")}} for p in R.keys() & N.keys()]
    t, p = pd.DataFrame(team), pd.DataFrame(player)
    print(f"{season}: {t.fixture.nunique()} matches with real shot data, {skipped} without or incomplete; {len(p):,} player rows")
    for n, d, cs in (("team", t, ("xG", "npxG", "shots")), ("player", p, ("xG", "xA", "shots", "key_passes", "time", "assists"))):
        for c in cs:
            x, y = d[f"{c}_real"], d[f"{c}_new"]
            print(f"  {n:6s} {c:10s} corr {x.corr(y):.3f}  mean {x.mean():.3f} -> {y.mean():.3f}  mean abs diff {(x - y).abs().mean():.3f}  largest {(x - y).abs().max():.2f}")
    print(f"  penalties: {(t.pen_real > .1).sum()} team-matches with one, {((t.pen_real > .1) & (t.pen_new > .1)).sum()} found, {((t.pen_real < .1) & (t.pen_new > .1)).sum()} false")


def fit(season="2025-26"):
    import statsmodels.api as sm
    M, S, P, f = load(season)
    S = S[S.player_id.notna()].merge(M[["match_id", "fixture"]], on="match_id")
    S = S.assign(element=S.player_id.astype(int), pg=S.situation.eq("penalty") & S.outcome.eq("goal"))
    P = P.merge(M[["match_id", "fixture"]], on="match_id").assign(element=lambda d: d.player_id.astype(int))[["fixture", "element", "chances_created"]]
    d = f[(f.minutes > 0) & f.fixture.isin(S.fixture)].merge(S.groupby(["fixture", "element"]).agg(n=("pg", "size"), pg=("pg", "sum")).reset_index(), on=["fixture", "element"], how="left").merge(P, on=["fixture", "element"], how="left")
    d[["n", "pg", "chances_created"]] = d[["n", "pg", "chances_created"]].astype(float).fillna(0)
    for c in ("expected_goals", "expected_assists", "threat", "creativity"):
        d[c] = d[c].astype(float)
    k, g = d[d.expected_goals > 0], d[(d.goals_scored > 0) & (d.expected_goals >= .78)]
    one = lambda x: np.ones(len(x))
    print("FPL_SHOTS", sm.OLS(k.n - 1, np.c_[one(k), k.threat, np.sqrt(k.threat), k.expected_goals]).fit().params.round(4).tolist())
    print("FPL_CHANCES", sm.OLS(d.chances_created, np.c_[d.creativity, d.expected_assists]).fit().params.round(4).tolist())
    print("FPL_PEN", sm.Logit((g.pg > 0).astype(int), np.c_[one(g), g.threat, g.expected_goals, g.goals_scored]).fit(disp=0).params.round(3).tolist())


if __name__ == "__main__":
    fit() if "--fit" in sys.argv else check(next((a for a in sys.argv[1:] if a[:2] == "20"), "2026-27"))
