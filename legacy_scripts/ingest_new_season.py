#!/usr/bin/env python3
"""
Fold the new per-season Understat exports into the legacy-schema files the
pipeline already reads.

WHY A TRANSLATION LAYER RATHER THAN A REWRITE. The weekly extraction agent
writes a different shape from the historical dump: one directory per league
season, with columns renamed (game_id/minutes/xg instead of
match_id/time/xG) and no h_a flag. Every script downstream -- the crosswalk,
the rate pool, the rebuild -- reads the legacy shape. Rewriting all of them
to accept both would spread the new schema through the codebase; translating
once, here, keeps the change in a single file that the weekly refresh re-runs.

THREE THINGS THIS HAS TO GET RIGHT.

  1. IDs must stay in Understat's global namespace. Verified: the new
     game_ids continue the legacy sequence and 393 of 416 new player_ids
     already exist in the historical file with identical names. So the
     crosswalk, which keys on player_id, keeps working untouched.

  2. The two sources OVERLAP. The historical dump already runs into the new
     season (legacy match_id to 31,199; the new export starts at 31,180).
     Rows are therefore deduplicated on (match_id, player_id) with the NEW
     file winning, because it is the one being refreshed weekly.

  3. Fixtures that have not been played yet are in the schedule but carry no
     result. They are dropped -- a scheduled fixture with no data would
     otherwise enter the rate pool as a genuine zero-shot appearance and
     drag every player's lagged rate down.

Season labels are translated too: the exports use 2627, the historical files
use the start year (2026), and the crosswalk filters on season >= 2016.

Writes merged files to understat_merged/, which league_cfg now points at.
"""
import glob
import os

import numpy as np
import pandas as pd

SRC_LEGACY = "/mnt/user-data/uploads/Betting model data/understat"
SRC_NEW = "/mnt/user-data/uploads/Downloads/understat_data"
OUT = "/home/claude/work/understat_merged"

# legacy prefix  ->  new per-season directory glob
LEAGUES = {
    "EPL": "ENG_Premier_League_*",
    "La_liga": "ESP_La_Liga_*",
    "Bundesliga": "GER_Bundesliga_*",
    "Serie_A": "ITA_Serie_A_*",
}

PMS_RENAME = {"game_id": "match_id", "minutes": "time", "xg": "xG", "xa": "xA",
              "xg_chain": "xGChain", "xg_buildup": "xGBuildup",
              "yellow_cards": "yellow_card", "red_cards": "red_card"}
SHOT_RENAME = {"game_id": "match_id", "xg": "xG", "location_x": "X",
               "location_y": "Y", "body_part": "shotType",
               "assist_player": "player_assisted"}


def season_start_year(s):
    """'2627' -> 2026 ; already-an-int legacy label passes through."""
    s = str(s)
    if len(s) == 4 and s.isdigit() and int(s[:2]) < 90:
        return 2000 + int(s[:2])
    return int(s)


def load_new(d):
    """One season directory -> (player_match_stats, shots) in legacy shape."""
    sched = pd.read_csv(f"{d}/schedule.csv")
    # a fixture with no data has not been played; it must not become a row
    played = sched[sched.get("has_data", True).astype(bool)] if "has_data" in sched \
        else sched
    meta = played[["game_id", "date", "home_team", "away_team"]].copy()

    pms = pd.read_csv(f"{d}/player_match_stats.csv")
    pms = pms.merge(meta, on="game_id", how="inner")
    pms["h_a"] = np.where(pms.team == pms.home_team, "h", "a")
    pms = pms.rename(columns=PMS_RENAME)
    pms["season"] = pms.season.map(season_start_year)

    sh = pd.read_csv(f"{d}/shots.csv")
    sh = sh.merge(meta[["game_id", "home_team", "away_team"]], on="game_id",
                  how="inner")
    sh = sh.rename(columns=SHOT_RENAME)
    sh["h_team"] = sh.home_team
    sh["a_team"] = sh.away_team
    sh["h_a"] = np.where(sh.team == sh.h_team, "h", "a")
    sh["season"] = sh.season.map(season_start_year)
    return pms, sh


def merge(legacy_path, new_frames, keys, label):
    old = pd.read_csv(legacy_path)
    if not new_frames:
        print(f"    {label}: no new data, legacy unchanged ({len(old):,} rows)")
        return old
    new = pd.concat(new_frames, ignore_index=True)
    new = new[[c for c in new.columns if c in old.columns or c in keys]]
    for c in old.columns:
        if c not in new.columns:
            new[c] = np.nan
    new = new[old.columns]
    before = len(old)
    # NEW WINS on collision: it is the file being refreshed weekly
    both = pd.concat([old, new], ignore_index=True)
    both = both.drop_duplicates(subset=keys, keep="last")
    added = len(both) - before
    replaced = len(old) + len(new) - len(both)
    print(f"    {label}: {before:,} legacy + {len(new):,} new "
          f"-> {len(both):,}  (+{added:,} new rows, {replaced:,} refreshed)")
    return both


def main():
    os.makedirs(OUT, exist_ok=True)
    print(f"merging into {OUT}\n")
    for prefix, pattern in LEAGUES.items():
        dirs = sorted(glob.glob(os.path.join(SRC_NEW, pattern)))
        print(f"{prefix}: {len(dirs)} new season dir(s) "
              f"{[os.path.basename(d) for d in dirs]}")
        pms_new, sh_new = [], []
        for d in dirs:
            try:
                p, s = load_new(d)
                pms_new.append(p)
                sh_new.append(s)
            except Exception as e:
                print(f"    !! {os.path.basename(d)} skipped: {e}")
        pms = merge(f"{SRC_LEGACY}/{prefix}_player_match_stats.csv", pms_new,
                    ["match_id", "player_id"], "player_match_stats")
        sh = merge(f"{SRC_LEGACY}/{prefix}_shots.csv", sh_new,
                   ["shot_id"], "shots")
        pms.to_csv(f"{OUT}/{prefix}_player_match_stats.csv", index=False)
        sh.to_csv(f"{OUT}/{prefix}_shots.csv", index=False)
        d = pd.to_datetime(sh.date, errors="coerce")
        print(f"    coverage now: {d.min().date()} .. {d.max().date()}, "
              f"{sh.match_id.nunique():,} matches\n")
    print(f"done -> {OUT}")


if __name__ == "__main__":
    main()
