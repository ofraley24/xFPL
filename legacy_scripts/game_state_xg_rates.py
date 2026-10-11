"""
Team-specific, game-state-dependent xG rate.

Reconstructs running score from Understat shot-level data (h_goals/a_goals
in the shots file are the FINAL score, constant across all rows for a
match -- verified empirically, 0/20 mismatches on random sample -- so the
running score has to be rebuilt from Goal/OwnGoal events ordered by
minute).

Game state is defined from the shooting team's own perspective:
    diff = team's own goals - opponent's goals, clipped to [-2, +2]
so the five buckets are: -2 (2+ down), -1, 0 (level), +1, +2 (2+ up).

A shot's game state is the state BEFORE that shot's minute (goals scored
strictly in an earlier minute). Goals scored in the same minute as a shot
do not change that shot's assigned state -- Understat doesn't give
second-level precision, so this is the cleanest unambiguous convention.

Match length is assumed to be 95 minutes (90 + an average stoppage-time
allowance) for duration accounting, since the shots file carries no
official full-time-whistle minute. This is a documented simplification,
not a precise per-match figure.
"""
import pandas as pd
import numpy as np
from itertools import groupby

MATCH_END_BASELINE = 95  # 90 + an average stoppage-time allowance


def match_end(g: pd.DataFrame) -> int:
    """95 minutes, extended if any shot in this match was recorded later
    (heavy stoppage time) -- otherwise those shots would fall outside
    every segment and get silently dropped from the duration accounting."""
    return max(MATCH_END_BASELINE, int(g.minute.max()) + 1)


def build_state_segments(shots_df: pd.DataFrame) -> pd.DataFrame:
    """One row per (match, team, contiguous game-state segment): how many
    minutes that team spent at that score-differential."""
    records = []
    for mid, g in shots_df.groupby("match_id", sort=False):
        g = g.sort_values(["minute", "shot_id"])
        h_team = g.h_team.iloc[0]
        a_team = g.a_team.iloc[0]
        end = match_end(g)

        goal_rows = g[g.result.isin(["Goal", "OwnGoal"])]
        events = []
        for r in goal_rows.itertuples():
            if r.result == "Goal":
                side = r.h_a
            else:
                side = "a" if r.h_a == "h" else "h"
            events.append((r.minute, side))
        events.sort(key=lambda x: x[0])

        h_cum, a_cum = 0, 0
        seg_start = 0
        segments = []
        for minute, grp in groupby(events, key=lambda x: x[0]):
            if minute > seg_start:
                segments.append((seg_start, minute, h_cum, a_cum))
            for _, side in grp:
                if side == "h":
                    h_cum += 1
                else:
                    a_cum += 1
            seg_start = minute
        if seg_start < end:
            segments.append((seg_start, end, h_cum, a_cum))

        for s, e, hc, ac in segments:
            dur = e - s
            if dur <= 0:
                continue
            records.append((mid, h_team, "h", s, e, dur, int(np.clip(hc - ac, -2, 2))))
            records.append((mid, a_team, "a", s, e, dur, int(np.clip(ac - hc, -2, 2))))

    return pd.DataFrame(
        records, columns=["match_id", "team", "side", "start", "end", "duration", "diff"]
    )


def assign_shot_state(shots_df: pd.DataFrame) -> pd.DataFrame:
    """Tag every shot with the shooting team's game state before that
    shot's minute (own goals minus opponent goals, strictly-prior-minute
    convention, clipped to [-2, +2])."""
    out = []
    for mid, g in shots_df.groupby("match_id", sort=False):
        g = g.sort_values(["minute", "shot_id"])
        goal_rows = g[g.result.isin(["Goal", "OwnGoal"])]
        events = []
        for r in goal_rows.itertuples():
            if r.result == "Goal":
                side = r.h_a
            else:
                side = "a" if r.h_a == "h" else "h"
            events.append((r.minute, side))
        events.sort(key=lambda x: x[0])

        # cumulative goals strictly before each distinct minute
        h_cum, a_cum = 0, 0
        idx = 0
        n = len(events)
        # events already sorted; walk shots in minute order, advancing
        # the goal pointer only past goals with minute < shot minute
        h_states = []
        a_states = []
        gi = 0
        for r in g.itertuples():
            while gi < n and events[gi][0] < r.minute:
                if events[gi][1] == "h":
                    h_cum += 1
                else:
                    a_cum += 1
                gi += 1
            h_states.append(h_cum)
            a_states.append(a_cum)
        g = g.copy()
        g["h_cum_before"] = h_states
        g["a_cum_before"] = a_states
        out.append(g)
    shots_tagged = pd.concat(out, ignore_index=True)
    own_cum = np.where(shots_tagged.h_a == "h", shots_tagged.h_cum_before, shots_tagged.a_cum_before)
    opp_cum = np.where(shots_tagged.h_a == "h", shots_tagged.a_cum_before, shots_tagged.h_cum_before)
    shots_tagged["diff"] = np.clip(own_cum - opp_cum, -2, 2)
    shots_tagged["team"] = np.where(shots_tagged.h_a == "h", shots_tagged.h_team, shots_tagged.a_team)
    return shots_tagged


STATE_LABELS = {-2: "2+ down", -1: "1 down", 0: "level", 1: "1 up", 2: "2+ up"}

if __name__ == "__main__":
    shots = pd.read_csv("understat/EPL_shots.csv")

    segments = build_state_segments(shots)
    tagged = assign_shot_state(shots)

    # sanity check: total minutes accounted for per match/team == that
    # match's assumed length (95, extended for matches with late shots)
    ends = shots.groupby("match_id").apply(match_end, include_groups=False)
    check = segments.groupby(["match_id", "team"]).duration.sum()
    expected = check.index.get_level_values("match_id").map(ends)
    assert (check.values == expected.values).all(), "duration accounting doesn't sum to match length"

    minutes_by_state = segments.groupby("diff").duration.sum()
    xg_by_state = tagged.groupby("diff").xG.sum()
    shots_by_state = tagged.groupby("diff").size()

    pooled = pd.DataFrame(
        {
            "minutes": minutes_by_state,
            "xG": xg_by_state,
            "shots": shots_by_state,
        }
    )
    pooled["xG_per90"] = pooled.xG / pooled.minutes * 90
    pooled["shots_per90"] = pooled.shots / pooled.minutes * 90
    pooled.index = pooled.index.map(STATE_LABELS)
    pooled = pooled.reindex(["2+ down", "1 down", "level", "1 up", "2+ up"])
    print("=== League-wide (pooled) EPL, 2014-2026 ===")
    print(pooled.to_string())
    print()
    print(f"total matches: {shots.match_id.nunique()}, total shots: {len(shots)}")

    segments.to_csv("state_segments_epl.csv", index=False)
    tagged.to_csv("shots_tagged_epl.csv", index=False)
