#!/usr/bin/env python3
"""Core-Insights (Opta via FotMob) against Understat, for the stand-in used while Understat is offline
(pipeline/core_insights.py).

1  FIT on 2024-25 (player-match): factor = sum Understat / sum Core-Insights for npxG (penalties removed at
   each source's own penalty xG, counts from Understat) and xA. Written to data/interim/core_insights_scale.json.
2  CHECK on 2025-26 (not used for the fit): every match converted with pipeline/core_insights.convert_match and
   compared with Understat's own rows: team-match npxG, shots, penalties; player-match npxG, xA, shots, minutes,
   starter / substitute; goal consistency; shot coordinates.
Report: docs/CORE_INSIGHTS_QC.md. --compare A_DIR B_DIR: section 3 from two pipeline copies (stress test).
--write-merged DIR: also write Understat merged-format EPL tables with every 2025-26 match replaced by the
converted one (for the full-pipeline stress test, docs/CORE_INSIGHTS_QC.md section 3).
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))
import core_insights as CI  # noqa: E402
from config import MATCH_COLS, PMS_COLS, SHOT_COLS, TEAM_COLS  # noqa: E402

DATA = ROOT / "data"
US = DATA / "understat_clean"
OPTA_PEN = 0.7884


def understat(season_us):
    pms = pd.read_csv(US / "EPL_player_match_stats.csv", low_memory=False)
    sh = pd.read_csv(US / "EPL_shots.csv", low_memory=False)
    return pms[pms.season == season_us], sh[sh.season == season_us], pms


def maps(season):
    cw = pd.read_csv(DATA / "crosswalk" / "fixture_crosswalk.csv")
    cw = cw[cw.season == season]
    pcw = pd.read_csv(DATA / "crosswalk" / "player_crosswalk.csv")
    return cw, dict(zip(pcw.code, pcw.us_player_id))


def fit(sha):
    M, _, P = CI.load_season("2024-2025", sha)
    cw, us_of_code = maps("2024-25")
    pl = CI.csv(sha, "data/2024-2025/players/players.csv")
    M = M.merge(cw[["fpl_home_id", "fpl_away_id", "us_match_id"]], left_on=["fpl_home", "fpl_away"],
                right_on=["fpl_home_id", "fpl_away_id"], how="inner")
    P = P.merge(M[["match_id", "us_match_id"]], on="match_id").merge(pl[["player_id", "player_code"]], on="player_id")
    P["us_player_id"] = P.player_code.map(us_of_code)
    up, us, _ = understat(2024)
    us = us[us.result != "OwnGoal"]
    pen = us[us.situation == "Penalty"].groupby(["match_id", "player_id"]).size().rename("pens")
    npx = us[us.situation != "Penalty"].groupby(["match_id", "player_id"]).xG.sum().rename("us_npxg")
    x = P[P.minutes_played.fillna(0) > 0].merge(up[["match_id", "player_id", "xA", "time"]], left_on=["us_match_id", "us_player_id"],
                                               right_on=["match_id", "player_id"], suffixes=("", "_us"))
    x = x.join(pen, on=["us_match_id", "us_player_id"]).join(npx, on=["us_match_id", "us_player_id"]).fillna(
        {"pens": 0, "us_npxg": 0, "xg": 0, "xa": 0})
    x["ci_npxg"] = (x.xg - OPTA_PEN * x.pens).clip(lower=0)
    out = {"fitted_on": "2024-25 EPL player-matches (Core-Insights playermatchstats vs Understat)",
           "n_player_matches": int(len(x)), "n_matches": int(x.us_match_id.nunique()),
           "npxg": {"factor": round(float(x.us_npxg.sum() / x.ci_npxg.sum()), 4),
                    "corr": round(float(x[["us_npxg", "ci_npxg"]].corr().iloc[0, 1]), 3)},
           "xa": {"factor": round(float(x.xA.sum() / x.xa.sum()), 4),
                  "corr": round(float(x[["xA", "xa"]].corr().iloc[0, 1]), 3)},
           "penalty_xg": {"understat": CI.US_PEN_XG, "opta": OPTA_PEN},
           "core_insights_commit": sha, "written_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%MZ")}
    CI.SCALE_FILE.parent.mkdir(parents=True, exist_ok=True)
    CI.SCALE_FILE.write_text(json.dumps(out, indent=1))
    return out


def convert_season(sha, season="2025-26", season_us=2025, ci_season="2025-2026"):
    """Every match of a season converted; returns merged-format frames (matches, shots, pms, team rows)."""
    M, S, P = CI.load_season(ci_season, sha)
    cw, us_of_code = maps(season)
    up, us, allpms = understat(season_us)
    pos_of_us = CI.last_us_positions(allpms[allpms.season < season_us])
    name_of_us = allpms.drop_duplicates("player_id", keep="last").set_index("player_id").player.to_dict()
    um = pd.read_csv(US / "EPL_matches.csv", low_memory=False)
    um = um[um.season == season_us].set_index("match_id")
    tid = up.drop_duplicates(["match_id", "h_a"]).set_index(["match_id", "h_a"]).team_id
    fpl = pd.read_csv(DATA / "fpl" / "fpl_player_match.csv", low_memory=False)
    fpl = fpl[fpl.season == season]
    M = M.merge(cw[["fpl_home_id", "fpl_away_id", "us_match_id", "fixture"]], left_on=["fpl_home", "fpl_away"],
                right_on=["fpl_home_id", "fpl_away_id"], how="inner")
    scale = CI.load_scale()
    mrows, srows, prows, trows = [], [], [], []
    for cm in M.itertuples():
        u = um.loc[cm.us_match_id]
        h = {"id": str(tid[(cm.us_match_id, "h")]), "title": u.home_team}
        a = {"id": str(tid[(cm.us_match_id, "a")]), "title": u.away_team}
        f = fpl[fpl.fixture == cm.fixture]
        e, sj, rj, th, ta = CI.convert_match(cm.us_match_id, h, a, u.date, cm, S[S.match_id == cm.match_id],
                                             P[P.match_id == cm.match_id], f, us_of_code, pos_of_us, name_of_us, scale)
        mrows.append({"league": "EPL", "season": season_us, "match_id": e["id"], "isResult": "true", "date": e["datetime"],
                      "home_team": h["title"], "away_team": a["title"], "home_goals": e["goals"]["h"],
                      "away_goals": e["goals"]["a"], "home_xG": e["xG"]["h"], "away_xG": e["xG"]["a"]})
        for side in "ha":
            srows += [{**s, "league": "EPL", "season": season_us, "shot_id": s["id"]} for s in sj[side]]
            prows += [{**r, "league": "EPL", "season": season_us, "match_id": e["id"], "roster_id": r["id"]}
                      for r in rj[side].values()]
        for side, t in (("h", th), ("a", ta)):
            tt = h if side == "h" else a
            trows.append({**t, "league": "EPL", "season": season_us, "team_id": tt["id"], "team_title": tt["title"],
                          "ppda_att": "", "ppda_def": "", "ppda_allowed_att": "", "ppda_allowed_def": ""})
    return (pd.DataFrame(mrows).reindex(columns=MATCH_COLS), pd.DataFrame(srows).reindex(columns=SHOT_COLS),
            pd.DataFrame(prows).reindex(columns=PMS_COLS), pd.DataFrame(trows).reindex(columns=TEAM_COLS), M, S)


def check(sha, fitres):
    mt, st, pt, tt, M, S = convert_season(sha)
    up, us, _ = understat(2025)
    lines = []
    for df in (st, pt):
        for c in ("xG", "xA", "time", "minute", "X", "Y"):
            if c in df:
                df[c] = pd.to_numeric(df[c], errors="coerce")
    for d in (st, us):
        d["pen"] = d.situation.eq("Penalty")
        d["og"] = d.result.eq("OwnGoal")
        d["match_id"] = d.match_id.astype(int)
    agg = lambda d: d[~d.og].groupby(["match_id", "h_a"]).agg(shots=("pen", lambda p: (~p).sum()), pens=("pen", "sum"),
                                                              npxg=("xG", lambda x: x[~d.loc[x.index, "pen"]].sum()))
    a, b = agg(st).add_prefix("ci_"), agg(us).add_prefix("us_")
    t = a.join(b, how="outer").fillna(0)
    rep = {"team-matches": len(t)}
    for c in ("shots", "pens", "npxg"):
        rep[f"team {c}: ratio Understat / converted"] = round(t[f"us_{c}"].sum() / t[f"ci_{c}"].sum(), 4)
        rep[f"team {c}: corr"] = round(t[[f"us_{c}", f"ci_{c}"]].corr().iloc[0, 1], 3)
    rep["team npxg: mean abs diff"] = round((t.us_npxg - t.ci_npxg).abs().mean(), 3)
    # goals: shots (Goal + OwnGoal) == score, the Understat validation's C5
    gl = mt.assign(g=mt.home_goals.astype(int) + mt.away_goals.astype(int)).g.sum()
    rep["C5 goals from shots (Goal+OwnGoal) == match goals"] = f"{int((st.result.isin(['Goal', 'OwnGoal'])).sum())} vs {int(gl)}"
    # player-match
    pt["match_id"] = pt.match_id.astype(int)
    pt["player_id"] = pt.player_id.astype(int)
    upx = up.assign(match_id=up.match_id.astype(int))
    x = pt.merge(upx, on=["match_id", "player_id"], how="outer", suffixes=("_ci", "_us"), indicator=True)
    rep["player-matches: both / converted only / Understat only"] = " / ".join(str(int((x._merge == k).sum()))
                                                                               for k in ("both", "left_only", "right_only"))
    rep["converted rows with a synthetic Understat id (player new to Understat)"] = int((pt.player_id >= 90_000_000).sum())
    x = x[x._merge == "both"]
    for c in ("xG", "xA", "time"):
        u, v = pd.to_numeric(x[f"{c}_us"]), pd.to_numeric(x[f"{c}_ci"])
        rep[f"player {c}: ratio, corr"] = f"{u.sum() / v.sum():.4f}, {np.corrcoef(u, v)[0, 1]:.3f}"
    rep["player starter/substitute agreement"] = round(((x.position_us == "Sub") == (x.position_ci == "Sub")).mean(), 4)
    rep["player shots agreement (exact)"] = round((pd.to_numeric(x.shots_us) == pd.to_numeric(x.shots_ci)).mean(), 4)
    # coordinates: shots matched on (match, player, minute)
    k = ["match_id", "player_id", "minute"]
    us["player_id"] = us.player_id.astype(int)
    st["player_id"] = pd.to_numeric(st.player_id)
    c = st.drop_duplicates(k, keep=False).merge(us.assign(minute=us.minute.astype(int)).drop_duplicates(k, keep=False), on=k)
    rep["shots matched on (match, player, minute)"] = len(c)
    rep["shot X / Y: corr"] = f"{np.corrcoef(c.X_x, c.X_y)[0, 1]:.3f} / {np.corrcoef(c.Y_x, c.Y_y)[0, 1]:.3f}"
    rep["shot X / Y: mean abs diff"] = f"{(c.X_x - c.X_y).abs().mean():.3f} / {(c.Y_x - c.Y_y).abs().mean():.3f}"
    rep["shot xG (non-penalty, matched): corr"] = round(np.corrcoef(c.xG_x[~c.pen_x], c.xG_y[~c.pen_x])[0, 1], 3)
    return rep, (mt, st, pt, tt)


def write_merged(out, frames, season_us=2025):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for (name, df) in zip(("matches", "shots", "player_match_stats", "team_match_stats"), frames):
        old = pd.read_csv(DATA / "understat_merged" / f"EPL_{name}.csv", dtype=str, keep_default_na=False)
        new = df.astype(str).replace({"nan": "", "None": ""})
        if name == "matches":   # unplayed 2025 rows cannot exist (season finished); keep column order
            pass
        kept = old[old.season != str(season_us)]
        pd.concat([kept, new], ignore_index=True)[list(old.columns)].to_csv(out / f"EPL_{name}.csv", index=False)
        print(f"  {name}: {len(old):,} -> {len(kept) + len(new):,} rows ({len(new):,} converted)")


def compare(a_dir, b_dir):
    """Stress test, section 3: the sealed 2025-26 predictions (model trained on seasons up to 2024-25) from two
    copies of the pipeline, A on Understat and B with every 2025-26 EPL match taken from Core-Insights."""
    k = ["element", "fixture"]
    cols = k + ["round", "position", "total_points", "goals_scored", "assists", "xp", "cdf_lo", "cdf_hi", "e_goals", "e_assists"]
    A = pd.read_parquet(Path(a_dir) / "data/analysis/xp_predictions_sealed.parquet", columns=cols)
    B = pd.read_parquet(Path(b_dir) / "data/analysis/xp_predictions_sealed.parquet", columns=cols)
    x = A.merge(B, on=k, suffixes=("_a", "_b"))
    y = x.total_points_a
    rows = []
    for arm in "ab":
        lp = np.log(np.clip(x[f"cdf_hi_{arm}"] - x[f"cdf_lo_{arm}"], 1e-6, None))
        x[f"ae_{arm}"], x[f"se_{arm}"], x[f"ls_{arm}"] = (x[f"xp_{arm}"] - y).abs(), (x[f"xp_{arm}"] - y) ** 2, lp
        rows.append({"arm": {"a": "A Understat", "b": "B Core-Insights"}[arm], "rows": len(x),
                     "mean xP": x[f"xp_{arm}"].mean(), "mean points": y.mean(), "MAE": x[f"ae_{arm}"].mean(),
                     "RMSE": np.sqrt(x[f"se_{arm}"].mean()), "log score": x[f"ls_{arm}"].mean(),
                     "goals: E/actual": x[f"e_goals_{arm}"].sum() / x.goals_scored_a.sum(),
                     "assists: E/actual": x[f"e_assists_{arm}"].sum() / x.assists_a.sum()})
    t = pd.DataFrame(rows).round(4)
    g = x.groupby("round_a")
    diff = {}
    for m, sign in (("ae", 1), ("ls", -1)):
        d = g[f"{m}_b"].mean() - g[f"{m}_a"].mean()
        diff[m] = (d.mean(), d.std(ddof=1) / np.sqrt(len(d)))
    dxp = x.xp_b - x.xp_a
    by_pos = x.assign(d=dxp.abs()).groupby("position_a").d.mean().round(3).to_dict()
    md = ["## 3 Stress test: all of 2025-26 from Core-Insights", "",
          "Two copies of the pipeline, identical except that copy B replaces every 2025-26 EPL match (380) with the",
          "converted Core-Insights data before rebuilding crosswalk, team ratings, features and the sealed 2025-26",
          "predictions (13_xp_model.py --sealed, trained on seasons up to 2024-25 in both). Live use replaces only",
          "the gameweeks Understat has not published, so this is a far harsher test than the live case.", "",
          t.to_markdown(index=False), "",
          f"- B minus A, per gameweek (mean, s.e. over {g.ngroups} gameweeks): MAE {diff['ae'][0]:+.4f} (s.e. {diff['ae'][1]:.4f}); "
          f"log score {diff['ls'][0]:+.4f} (s.e. {diff['ls'][1]:.4f}; higher is better)",
          f"- xP, B vs A on the same player-fixture: corr {np.corrcoef(x.xp_a, x.xp_b)[0, 1]:.4f}, mean abs diff "
          f"{dxp.abs().mean():.3f}, 95th percentile abs diff {dxp.abs().quantile(0.95):.3f}, mean diff {dxp.mean():+.3f}",
          f"- mean abs xP diff by position: {by_pos}", ""]
    p = ROOT / "docs" / "CORE_INSIGHTS_QC.md"
    s = p.read_text().split("## 3 ", 1)[0].rstrip() + "\n\n"
    p.write_text(s + "\n".join(md))
    print("\n".join(md))


def main():
    if "--compare" in sys.argv:
        i = sys.argv.index("--compare")
        return compare(sys.argv[i + 1], sys.argv[i + 2])
    sha = CI.update_repo()
    f = fit(sha)
    print("fit (2024-25):", json.dumps({k: f[k] for k in ("n_player_matches", "npxg", "xa")}))
    rep, frames = check(sha, f)
    for k, v in rep.items():
        print(f"  {k}: {v}")
    md = ["# Core-Insights stand-in for Understat: QC", "",
          f"Written {f['written_utc']} by analysis/33_core_insights_check.py (Core-Insights commit {sha[:10]}).", "",
          "## 1 Scale factors (fitted on 2024-25)", "",
          f"- player-matches: {f['n_player_matches']:,} in {f['n_matches']} matches",
          f"- npxG: Understat / Core-Insights = **{f['npxg']['factor']}** (player-match corr {f['npxg']['corr']})",
          f"- xA: Understat / Core-Insights = **{f['xa']['factor']}** (player-match corr {f['xa']['corr']})",
          f"- penalties: Understat xG {CI.US_PEN_XG} each (Opta {OPTA_PEN})", "",
          "## 2 Check on 2025-26 (every match converted, against Understat's own rows; not used for the fit)", "",
          "| quantity | value |", "|---|---|"] + [f"| {k} | {v} |" for k, v in rep.items()] + [""]
    p = ROOT / "docs" / "CORE_INSIGHTS_QC.md"
    keep = p.read_text().split("## 3 ", 1)[1] if p.exists() and "## 3 " in p.read_text() else None
    p.write_text("\n".join(md) + ("\n## 3 " + keep if keep else ""))
    if "--write-merged" in sys.argv:
        write_merged(sys.argv[sys.argv.index("--write-merged") + 1], frames)


if __name__ == "__main__":
    main()
