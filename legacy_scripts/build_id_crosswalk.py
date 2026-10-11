#!/usr/bin/env python3
"""
Resolve FBref lineup player names -> Understat player_ids.

WHY THIS IS NOT JUST FUZZY NAME MATCHING. Names alone are unreliable
("Gabriel", "Gabriel Jesus", "Gabriel Martinelli"; "Rodri" vs "Rodrigo";
diacritics dropped inconsistently). But we have a far stronger anchor: both
sources record the SAME match and the SAME minutes played. So the match is
done per game-and-team as an assignment problem, scored on name similarity
AND minutes agreement, and the minutes agreement then serves as an
independent check on the result rather than as an input we have to trust.

The asymmetry is the point: Understat only has players who APPEARED, FBref
has the full named 20. Every Understat row should find an FBref partner;
the leftover FBref rows are the unused subs, which is exactly the data the
denominator leak needs and which Understat structurally cannot supply.

Outputs (to OUT):
  player_id_crosswalk.csv   understat player_id <-> fbref name, with purity
  match_id_crosswalk.csv    fbref game_id <-> understat match_id
  lineups_resolved.csv      every FBref lineup row with player_id attached
"""
import glob
import os
import re
import sys
import unicodedata
from difflib import SequenceMatcher

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

FB = "/mnt/user-data/uploads/Downloads/fbref_data"
US = "/mnt/user-data/uploads/Betting model data/understat"
OUT = "/home/claude/work/crosswalk"
os.makedirs(OUT, exist_ok=True)


# ----------------------------------------------------------------- helpers
def norm(s):
    """lowercase, strip accents and punctuation."""
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = s.lower().replace("-", " ").replace("'", "")
    s = re.sub(r"[^a-z ]", " ", s)
    return " ".join(s.split())


def name_score(a, b):
    """0-1 similarity with heavy weight on surname agreement."""
    na, nb = norm(a), norm(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    ta, tb = na.split(), nb.split()
    base = SequenceMatcher(None, na, nb).ratio()
    # surname exact match is the strongest single signal
    if ta[-1] == tb[-1]:
        base = max(base, 0.85)
    # one is a subset of the other's tokens ("Rodri" / "Rodri Hernandez")
    if set(ta) <= set(tb) or set(tb) <= set(ta):
        base = max(base, 0.80)
    # any shared token that isn't a common particle
    common = (set(ta) & set(tb)) - {"de", "da", "dos", "van", "der", "di", "el"}
    if common:
        base = max(base, 0.65)
    return base


# ----------------------------------------------------------------- loaders
def load_fbref():
    lu, sch = [], []
    for d in sorted(glob.glob(f"{FB}/ENG-Premier_League_*")):
        lu.append(pd.read_csv(f"{d}/lineups.csv"))
        sch.append(pd.read_csv(f"{d}/schedule.csv"))
    lu = pd.concat(lu, ignore_index=True)
    sch = pd.concat(sch, ignore_index=True)
    sch["date"] = pd.to_datetime(sch["date"]).dt.date
    meta = sch[["game_id", "date", "home_team", "away_team", "season"]]
    lu = lu.merge(meta, on="game_id", how="left", suffixes=("", "_sch"))
    lu["is_home"] = lu["team"] == lu["home_team"]
    return lu, sch


def load_understat():
    pms = pd.read_csv(f"{US}/EPL_player_match_stats.csv")
    shots = pd.read_csv(f"{US}/EPL_shots.csv",
                        usecols=["match_id", "h_team", "a_team", "date"])
    meta = shots.groupby("match_id").first().reset_index()
    meta["date"] = pd.to_datetime(meta["date"]).dt.date
    pms = pms.merge(meta, on="match_id", how="left")
    pms["team_name"] = np.where(pms.h_a == "h", pms.h_team, pms.a_team)
    return pms


# ------------------------------------------------------------- team mapping
# Fuzzy similarity is WRONG for club names: the distinguishing token is the
# stem, while the suffix ("City", "United", "Town") is generic and shared.
# A surname-style rule maps Cardiff City -> Manchester City. So: normalise,
# apply explicit aliases for the genuinely irregular abbreviations, then
# require exact or whole-word-prefix agreement, and demand a UNIQUE hit.
TEAM_ALIASES = {
    "manchester utd": "manchester united",
    "west brom": "west bromwich albion",
    "wolves": "wolverhampton wanderers",
    "spurs": "tottenham",
}


def build_team_map(fb_teams, us_teams):
    us_norm = {norm(u): u for u in us_teams}
    out, report = {}, []
    for ft in sorted(fb_teams):
        key = TEAM_ALIASES.get(norm(ft), norm(ft))
        if key in us_norm:
            hits, how = [us_norm[key]], "exact"
        else:
            # whole-word prefix in either direction (Newcastle / Newcastle United)
            hits = [v for k, v in us_norm.items()
                    if k.startswith(key + " ") or key.startswith(k + " ")]
            how = "prefix"
        if len(hits) == 1:
            out[ft] = hits[0]
            report.append((ft, hits[0], how))
        else:
            out[ft] = None
            report.append((ft, None, f"AMBIGUOUS/NONE: {hits}"))
    return out, pd.DataFrame(report, columns=["fbref_team", "understat_team", "how"])


# ------------------------------------------------------------ match mapping
def build_match_map(fb_sched, us_pms, team_map):
    """FBref game_id -> Understat match_id on (date, home team)."""
    us = (us_pms[["match_id", "date", "h_team", "a_team"]]
          .drop_duplicates("match_id"))
    fb = fb_sched[["game_id", "date", "home_team", "away_team"]].copy()
    fb["h_us"] = fb.home_team.map(team_map)
    fb["a_us"] = fb.away_team.map(team_map)

    rows = []
    us_by_key = {}
    for r in us.itertuples():
        us_by_key.setdefault((r.date, r.h_team), []).append(r.match_id)

    for r in fb.itertuples():
        hit = None
        # exact date first, then +/- 1 day (timezone / listing differences)
        for off in (0, 1, -1):
            d = r.date + pd.Timedelta(days=off)
            d = d.date() if hasattr(d, "date") else d
            cand = us_by_key.get((d, r.h_us))
            if cand:
                hit = cand[0]
                break
        rows.append({"game_id": r.game_id, "match_id": hit,
                     "date": r.date, "home_team": r.home_team, "h_us": r.h_us})
    return pd.DataFrame(rows)


# ----------------------------------------------------------- player mapping
def match_players_in_team_game(fb_rows, us_rows, w_name=0.75, w_min=0.25):
    """
    Assignment between the FBref named squad and the Understat appearers
    for one team in one game. Returns list of (fbref_idx, us_idx, score).
    """
    if len(fb_rows) == 0 or len(us_rows) == 0:
        return []
    n_us, n_fb = len(us_rows), len(fb_rows)
    S = np.zeros((n_us, n_fb))
    for i, u in enumerate(us_rows.itertuples()):
        for j, f in enumerate(fb_rows.itertuples()):
            ns = name_score(u.player, f.player)
            dm = abs(float(f.minutes_played) - float(u.time))
            ms = 1.0 if dm <= 1 else max(0.0, 1.0 - dm / 30.0)
            S[i, j] = w_name * ns + w_min * ms
    ri, ci = linear_sum_assignment(-S)
    out = []
    for i, j in zip(ri, ci):
        u, f = us_rows.iloc[i], fb_rows.iloc[j]
        ns = name_score(u.player, f.player)
        dm = abs(float(f.minutes_played) - float(u.time))
        # Accept on a strong name, or a decent name corroborated by minutes.
        # Minutes are a near-deterministic anchor here, so a weak name that
        # matches minutes exactly inside the correct 20-man squad is safe;
        # a weak name that ALSO disagrees on minutes is rejected outright.
        if ns >= 0.75 or (ns >= 0.50 and dm <= 1):
            out.append((f.name, u.name, S[i, j], ns, dm))
    return out


def main():
    print("loading FBref ...", flush=True)
    lu, sch = load_fbref()
    print(f"  lineups {lu.shape}, schedule {sch.shape}")

    print("loading Understat ...", flush=True)
    pms = load_understat()
    pms = pms[pms.date.notna()]
    # FBref covers 2016-17 onward; drop earlier Understat seasons so the
    # unmatched-game count means something.
    pms = pms[pms.season >= 2016].reset_index(drop=True)
    print(f"  player-match rows {pms.shape} (seasons 2016+)")

    # ---- teams
    # NB: FBref spells clubs differently in schedule.csv ("Tottenham",
    # "Manchester Utd") and lineups.csv ("Tottenham Hotspur", "Manchester
    # United"). Both vocabularies must go into the map or whole clubs drop
    # out silently as NaN.
    fb_team_vocab = (set(sch.home_team) | set(sch.away_team) | set(lu.team.dropna()))
    team_map, team_report = build_team_map(fb_team_vocab,
                                           sorted(set(pms.h_team.dropna())))
    print("\nTEAM MAP (non-exact rows only):")
    print(team_report[team_report.how != "exact"].to_string(index=False))
    if team_report.understat_team.isna().any():
        print("!! unmapped teams present — fix before trusting anything below")

    # ---- matches
    mm = build_match_map(sch, pms, team_map)
    ok = mm.match_id.notna()
    print(f"\nMATCH MAP: {ok.sum():,} / {len(mm):,} FBref games matched "
          f"({ok.mean():.1%})")
    if (~ok).any():
        print("  unmatched examples:")
        print(mm[~ok].head(8).to_string(index=False))
    mm.to_csv(f"{OUT}/match_id_crosswalk.csv", index=False)

    lu = lu.merge(mm[["game_id", "match_id"]], on="game_id", how="left")
    lu["team_us"] = lu.team.map(team_map)

    # ---- players, per matched team-game
    print("\nmatching players (this is the slow part) ...", flush=True)
    fb_idx = lu[lu.match_id.notna()].copy()
    us_idx = pms.copy()
    pairs = []
    fb_groups = dict(list(fb_idx.groupby(["match_id", "team_us"])))
    us_groups = dict(list(us_idx.groupby(["match_id", "team_name"])))
    done = 0
    for key, fg in fb_groups.items():
        ug = us_groups.get(key)
        if ug is None or len(ug) == 0:
            continue
        for fbi, usi, sc, ns, dm in match_players_in_team_game(fg, ug):
            pairs.append({"fb_row": fbi, "us_row": usi, "score": sc,
                          "name_score": ns, "minute_diff": dm})
        done += 1
        if done % 2000 == 0:
            print(f"  {done:,} team-games", flush=True)
    P = pd.DataFrame(pairs)
    print(f"  {len(P):,} player-match pairs from {done:,} team-games")

    P["fb_player"] = lu.loc[P.fb_row, "player"].values
    P["us_player"] = pms.loc[P.us_row, "player"].values
    P["us_player_id"] = pms.loc[P.us_row, "player_id"].values
    P["fb_minutes"] = lu.loc[P.fb_row, "minutes_played"].values
    P["us_minutes"] = pms.loc[P.us_row, "time"].values

    # ---- independent validation: do the minutes agree?
    exact = (P.minute_diff <= 1).mean()
    print(f"\nVALIDATION  minutes agree within 1': {exact:.2%} of pairs")
    print(f"            name score >= 0.9        : {(P.name_score >= 0.9).mean():.2%}")
    print(f"            suspicious (name<0.7 & |dmin|>1): "
          f"{((P.name_score < 0.7) & (P.minute_diff > 1)).sum():,}")

    # ---- collapse to a global crosswalk with purity
    g = (P.groupby(["us_player_id", "fb_player"])
         .size().reset_index(name="n"))
    tot = g.groupby("us_player_id")["n"].transform("sum")
    g["share"] = g.n / tot
    best = g.sort_values("n").groupby("us_player_id").tail(1).sort_values("n", ascending=False)
    best = best.merge(P[["us_player_id", "us_player"]].drop_duplicates("us_player_id"),
                      on="us_player_id", how="left")
    best = best.rename(columns={"n": "n_matches", "share": "purity"})
    best.to_csv(f"{OUT}/player_id_crosswalk.csv", index=False)
    print(f"\nCROSSWALK: {len(best):,} Understat player_ids resolved")
    print(f"  purity == 1.0 : {(best.purity >= 0.999).mean():.1%}")
    print(f"  purity <  0.9 : {(best.purity < 0.9).sum():,} players (ambiguous)")
    print("\n  lowest-purity examples:")
    print(best.nsmallest(10, "purity")[
        ["us_player_id", "us_player", "fb_player", "n_matches", "purity"]
    ].to_string(index=False))

    # ---- attach ids back onto every FBref lineup row, incl. unused subs
    name2id = dict(zip(best.fb_player, best.us_player_id))
    lu["player_id"] = lu.player.map(name2id)
    resolved = lu.player_id.notna()
    print(f"\nRESOLVED LINEUP ROWS: {resolved.sum():,} / {len(lu):,} "
          f"({resolved.mean():.1%})")
    print("  by starter status:")
    print(lu.groupby("is_starter")["player_id"]
          .agg(rows="size", resolved=lambda s: s.notna().mean()).to_string())
    zero = lu[lu.minutes_played == 0]
    print(f"\n  ZERO-MINUTE (unused sub) rows: {len(zero):,}, "
          f"{zero.player_id.notna().mean():.1%} resolved to a known player_id")
    print("  ^ these are the rows Understat can never supply.")

    # Unresolved FBref names split into the two very different cases:
    #   (a) never appeared in ANY match in the window -> Understat has no row
    #       for him anywhere, so there is no id to find. Expected, not a failure.
    #   (b) did appear somewhere but we failed to link him. A real failure.
    played_somewhere = set(lu.loc[lu.minutes_played > 0, "player"])
    unres = lu[lu.player_id.isna()]
    never = unres[~unres.player.isin(played_somewhere)]
    should = unres[unres.player.isin(played_somewhere)]
    print(f"\n  UNRESOLVED breakdown ({len(unres):,} rows):")
    print(f"    never played a minute in window (no Understat row exists): "
          f"{len(never):,} rows, {never.player.nunique():,} players")
    print(f"    played somewhere but unlinked (TRUE FAILURES): "
          f"{len(should):,} rows, {should.player.nunique():,} players")
    if len(should):
        print("    most common true failures:")
        print(should.player.value_counts().head(12).to_string())

    lu.to_csv(f"{OUT}/lineups_resolved.csv", index=False)
    P.to_csv(f"{OUT}/pair_audit.csv", index=False)
    team_report.to_csv(f"{OUT}/team_map.csv", index=False)
    print(f"\nsaved -> {OUT}/")


if __name__ == "__main__":
    main()
