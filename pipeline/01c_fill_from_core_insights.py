#!/usr/bin/env python3
"""Fill EPL matches Understat has not published with FPL-Core-Insights data, in Understat's raw API format
(pipeline/core_insights.py; validation docs/CORE_INSIGHTS_QC.md).

Run by weekly_refresh.py only when the Understat fetch (01) failed, after the FPL tables (08) are built.
A match is filled when FPL marks its fixture finished, Understat's cached matches.json has it unplayed (or it
was filled before: refilled, so Core-Insights corrections come through) and Core-Insights has it finished.
Writes shots/<id>.json, rosters/<id>.json, the match entry in matches.json and both teams' rows in teams.json,
each marked "source": "core_insights", and lists every filled match in core_insights_fill.json next to them.
When Understat is back, 01_fetch_understat.py refetches every listed match and empties the list.

A finished match that Core-Insights still lacks (no shots, or not every goal's shot) STAND_IN_H hours after its kick-off is filled from FPL's own
xG, xA, goals and minutes instead (core_insights.fpl_standin; owner's decision 2026-12-28, docs/PROTOCOL_AMENDMENTS.md), marked
"standin": "fpl" in the manifest. At most MAX_STAND_IN of them; more, and the run fails as before. Every run tries the real data first.

    python pipeline/01c_fill_from_core_insights.py            # current season
    python pipeline/01c_fill_from_core_insights.py --standin-ready   # exit 0 if a stand-in can now be replaced by real data, else 3; writes nothing
    python pipeline/01c_fill_from_core_insights.py --dry-run  # report what would be filled
    python pipeline/01c_fill_from_core_insights.py --provisional  # also matches FPL marks finished_provisional
FPL sets a fixture's `finished` only when the whole gameweek is confirmed, so mid-gameweek every played match is
finished_provisional only. --provisional (pipeline/table_update.py, the mid-gameweek league table) fills those
too; the weekly refresh does not pass it, and it refills every Core-Insights match anyway.
"""
import json
import re
import sys
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import core_insights as CI  # noqa: E402
from config import RAW_API  # noqa: E402

DATA = CI.DATA
MANIFEST = "core_insights_fill.json"
STAND_IN_H, MAX_STAND_IN = 12, 2


def current_season():
    snaps = sorted(p for p in (DATA / "raw" / "fpl_api").iterdir() if (p / "bootstrap.json").exists())
    url = json.load(open(snaps[-1] / "bootstrap.json"))["game_config"]["settings"]["static_content_url"]
    y = int(re.search(r"/(\d{4})_\d{2}/", url).group(1))
    return str(y), f"{y}-{(y + 1) % 100:02d}", f"{y}-{y + 1}"


def load_manifest(base):
    p = base / MANIFEST
    return json.loads(p.read_text()) if p.exists() else {}


def complete(goals_h, goals_a, sj):
    return sum(x["result"] in ("Goal", "OwnGoal") for x in sj["h"] + sj["a"]) == goals_h + goals_a


def standin_ready():
    """Has Core-Insights posted the shots of a match that is filled from FPL's data?"""
    us_season, _, ci_season = current_season()
    todo = [v for v in load_manifest(RAW_API / "EPL" / us_season).values() if v.get("standin")]
    if not todo:
        print("no stand-in in use")
        return False
    M, S, _ = CI.load_season(ci_season, CI.update_repo(), gws=sorted({v["round"] for v in todo}))
    for v in todo:
        m = M[(M.fpl_home == v["home"]) & (M.fpl_away == v["away"])]
        s = S[S.match_id.isin(m.match_id)] if len(S) else S
        goals = int(s.outcome.isin(["goal", "ownGoal"]).sum()) if len(s) else 0
        ok = len(s) > 0 and goals >= v["goals"] - v["own_goals"]      # own goals are often not listed as shots
        print(f"fixture {v['fpl_fixture']}: {len(s)} shots, {goals} of {v['goals']} goals in Core-Insights" + (", ready" if ok else ""))
        if ok:
            return True
    return False


def main():
    if "--standin-ready" in sys.argv:
        sys.exit(0 if standin_ready() else 3)
    dry = "--dry-run" in sys.argv
    prov = "--provisional" in sys.argv
    us_season, season, ci_season = current_season()
    base = RAW_API / "EPL" / us_season
    matches = json.loads((base / "matches.json").read_text())
    teams = json.loads((base / "teams.json").read_text())
    manifest = load_manifest(base)

    fpl = pd.read_csv(DATA / "fpl" / "fpl_player_match.csv", low_memory=False)
    fpl = fpl[(fpl.season == season) & fpl.fixture_finished.astype(bool)]
    tx = pd.read_csv(DATA / "crosswalk" / "team_crosswalk.csv")
    tx = tx[tx.season == season].set_index("us_team").fpl_team_id.to_dict()
    # fixture teams from FPL's fixtures.json (fpl_player_match.team_id is the player's CURRENT club, so a
    # transferred player's old rows name the wrong team)
    snaps = sorted(p for p in (DATA / "raw" / "fpl_api").iterdir() if (p / "fixtures.json").exists())
    fx_done = [x for x in json.loads((snaps[-1] / "fixtures.json").read_text()) if x.get("finished") or (prov and x.get("finished_provisional"))]
    fixture_of = {(int(x["team_h"]), int(x["team_a"])): int(x["id"]) for x in fx_done}
    # the actual kickoff in Understat's convention (UK local time): Understat's schedule keeps a postponed or moved
    # match on its original date, and the crosswalk (10) pairs fixtures by kickoff within 36 hours
    uk = ZoneInfo("Europe/London")
    kick_of = {int(x["id"]): datetime.strptime(x["kickoff_time"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
               .astimezone(uk).strftime("%Y-%m-%d %H:%M:%S") for x in fx_done if x.get("kickoff_time")}

    todo = []
    for m in matches:
        if m.get("isResult") and m.get("source") != CI.SOURCE:
            continue
        h, a = tx.get(m["h"]["title"]), tx.get(m["a"]["title"])
        f = fixture_of.get((h, a)) if h and a else None
        if f is not None:
            todo.append((m, f, h, a))
    print(f"{season}: {len(todo)} EPL matches finished in FPL but not published by Understat")
    if not todo:
        return
    sha = CI.update_repo()
    M, S, P = CI.load_season(ci_season, sha)
    M = M[M.finished.astype(str).str.lower().eq("true")]
    ci_of = {(int(h), int(a)): r for h, a, r in zip(M.fpl_home, M.fpl_away, M.itertuples())}
    pms = pd.read_csv(DATA / "understat_clean" / "EPL_player_match_stats.csv", low_memory=False)
    pos_of_us = CI.last_us_positions(pms)
    name_of_us = pms.drop_duplicates("player_id", keep="last").set_index("player_id").player.to_dict()
    pcw = pd.read_csv(DATA / "crosswalk" / "player_crosswalk.csv")
    us_of_code = dict(zip(pcw.code, pcw.us_player_id))
    scale = CI.load_scale()

    filled, missing, unfill, stand = [], [], [], {}
    # finished (not just provisionally) and kicked off long enough ago
    old_enough = {int(x["id"]): x for x in fx_done if x.get("finished") and x.get("kickoff_time") and
                  (datetime.now(timezone.utc) - datetime.fromisoformat(x["kickoff_time"].replace("Z", "+00:00"))).total_seconds() / 3600 >= STAND_IN_H}

    def stand_in(m, f, h, a):
        """The match from FPL's data, or None if it is too soon or FPL has no xG for it."""
        q = fpl[fpl.fixture == f]
        if f not in old_enough or len(stand) >= MAX_STAND_IN or q.expected_goals.astype(float).sum() <= 0 or (q[q.minutes > 0].groupby("was_home").size() < 11).any():
            return None
        s, p = CI.fpl_standin(q)
        r = CI.convert_match(int(m["id"]), m["h"], m["a"], kick_of.get(f, m["datetime"]), None, s, p, q, us_of_code, pos_of_us, name_of_us, scale)
        gh, ga = int(r[0]["goals"]["h"]), int(r[0]["goals"]["a"])
        if not complete(gh, ga, r[1]):
            return None
        stand[int(m["id"])] = {"standin": "fpl", "round": int(old_enough[f]["event"]), "home": h, "away": a, "goals": gh + ga, "own_goals": int(q.own_goals.sum())}
        return r

    for m, f, h, a in todo:
        cm = ci_of.get((h, a))
        if fpl[fpl.fixture == f].empty:   # FPL tables built from a snapshot taken before the match
            missing.append(f"{m['h']['title']} v {m['a']['title']} (fixture {f}: no FPL player rows yet)")
            continue
        if cm is None and (r := stand_in(m, f, h, a)):
            filled.append((m, *r, None, f, sum(int(x["player_id"]) >= 90_000_000 for side in "ha" for x in r[2][side].values())))
            continue
        if cm is None:
            missing.append(f"{m['h']['title']} v {m['a']['title']} (fixture {f})")
            continue
        e, sj, rj, th, ta = CI.convert_match(int(m["id"]), m["h"], m["a"], kick_of.get(f, m["datetime"]), cm,
                                             S[S.match_id == cm.match_id], P[P.match_id == cm.match_id],
                                             fpl[fpl.fixture == f], us_of_code, pos_of_us, name_of_us, scale)
        n_syn = sum(int(r["player_id"]) >= 90_000_000 for side in "ha" for r in rj[side].values())
        # Core-Insights posts a match's score before its shots: a fill without every goal's shot would give the
        # ratings 0 xG (05_validate_data C5 would stop the run). Leave it for a later run, and undo an earlier fill.
        if not complete(int(e["goals"]["h"]), int(e["goals"]["a"]), sj):
            if r := stand_in(m, f, h, a):
                filled.append((m, *r, None, f, sum(int(x["player_id"]) >= 90_000_000 for side in "ha" for x in r[2][side].values())))
                continue
            g = sum(x["result"] in ("Goal", "OwnGoal") for x in sj["h"] + sj["a"])
            missing.append(f"{m['h']['title']} v {m['a']['title']} (fixture {f}: shots incomplete, {g} of "
                           f"{int(e['goals']['h']) + int(e['goals']['a'])} goals)")
            if m.get("source") == CI.SOURCE:
                unfill.append(m)
            continue
        filled.append((m, e, sj, rj, th, ta, cm, f, n_syn))
    for x in missing:
        print("  not in Core-Insights yet:", x)
    for m, e, sj, rj, th, ta, cm, f, n_syn in filled:
        print(f"  fill {m['id']} {m['h']['title']} {e['goals']['h']}-{e['goals']['a']} {m['a']['title']}  "
              f"xG {float(e['xG']['h']):.2f}-{float(e['xG']['a']):.2f}  shots {len(sj['h'])}+{len(sj['a'])}  "
              f"roster {len(rj['h'])}+{len(rj['a'])}" + (f"  ({n_syn} players new to Understat)" if n_syn else "")
              + ("  STAND-IN from FPL's xG (shots estimated): no shot data yet" if int(m["id"]) in stand else "")
              + (f"  (moved: Understat's schedule says {m['datetime']}, played {e['datetime']})" if e["datetime"] != m["datetime"] else ""))
    if dry:
        print("dry run: nothing written")
        return

    now = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    for m, e, sj, rj, th, ta, cm, f, n_syn in filled:
        (base / "shots").mkdir(exist_ok=True)
        (base / "rosters").mkdir(exist_ok=True)
        (base / "shots" / f"{m['id']}.json").write_text(json.dumps(sj))
        (base / "rosters" / f"{m['id']}.json").write_text(json.dumps(rj))
        was = m["datetime"]   # a refill may move the match off Understat's scheduled date: drop the old team rows too
        m.clear()
        m.update(e)
        for side, hist in (("h", th), ("a", ta)):
            t = teams[str(e[side]["id"])]
            t["history"] = [x for x in t["history"] if x["date"] not in (hist["date"], was)] + [hist]
            t["history"].sort(key=lambda x: x["date"])
        manifest[str(e["id"])] = {"ci_match_id": cm.match_id if cm is not None else None, **stand.get(int(e["id"]), {}), "fpl_fixture": f, "commit": sha, "filled_utc": now,
                                  "scale": scale, "players_new_to_understat": n_syn}
    for m in unfill:   # back to an unplayed fixture, as Understat lists one
        for side in "ha":
            t = teams[str(m[side]["id"])]
            t["history"] = [x for x in t["history"] if not (x["date"] == m["datetime"] and x.get("source") == CI.SOURCE)]
        for sub in ("shots", "rosters"):
            (base / sub / f"{m['id']}.json").unlink(missing_ok=True)
        manifest.pop(str(m["id"]), None)
        keep = {k: m[k] for k in ("id", "h", "a", "datetime")}
        m.clear()
        m.update({"id": keep["id"], "isResult": False, "h": keep["h"], "a": keep["a"], "goals": {"h": None, "a": None},
                  "xG": {"h": None, "a": None}, "datetime": keep["datetime"]})
        print(f"  unfilled {m['id']} {m['h']['title']} v {m['a']['title']} (shots incomplete)")
    (base / "matches.json").write_text(json.dumps(matches))
    (base / "teams.json").write_text(json.dumps(teams))
    (base / MANIFEST).write_text(json.dumps(manifest, indent=1))
    print(f"filled {len(filled)} matches; {len(manifest)} listed in {base / MANIFEST}")
    if missing:
        sys.exit(1)   # a finished FPL match with no data from either source: the forecast would be stale


if __name__ == "__main__":
    main()
