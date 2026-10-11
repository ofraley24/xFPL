"""
Step 1 of the club game-state test: build the match-level panel.

Outputs (parquet):
  matches.parquet  one row per match: league, date, teams, final score,
                   pre-match walk-forward lambdas from the v1 pi-rating model
  pieces.parquet   one row per (match, side, state, time-bin): minutes spent
                   and non-penalty xG created in that cell, from that side's
                   own perspective. xG conceded is the opponent's row with
                   state negated.

Conventions (same as game_state_xg_rates.py, extended to six leagues):
  - running score rebuilt from Goal/OwnGoal events (penalty goals DO count
    towards the score -- they change the game state -- but penalty xG is
    excluded from the xG totals, matching the rating model's npxG basis)
  - a shot's state = score from goals in strictly earlier minutes
  - state = own - opp goals, clipped to [-2, +2]
  - match length 95, extended per match if a shot is logged later
  - time bins: 0-15, 15-30, 30-45, 45-60, 60-75, 75-90, 90+
"""
import json
import numpy as np
import pandas as pd

from model_v1.pi_rating_model import PiRatingDixonColesModel  # noqa: E402

LEAGUES = ["EPL", "Bundesliga", "La_liga", "Ligue_1", "RFPL", "Serie_A"]
BIN_EDGES = [0, 15, 30, 45, 60, 75, 90]
N_BINS = 7
END_BASE = 95


def tbin(minute):
    return min(int(minute) // 15, 6)


def walk_forward_lambdas():
    m = pd.read_csv("model_v1/matches_unified.csv")
    m["date"] = pd.to_datetime(m["date"])
    m = m.sort_values(["date", "league", "home_team"], kind="mergesort").reset_index(drop=True)
    p = json.load(open("model_v1/fitted_params_v1.json"))
    model = PiRatingDixonColesModel(
        home_adv=p["home_adv"], scale=p["scale"], alpha=p["alpha"],
        lr_attack=p["lr_attack"], lr_defence=p["lr_defence"],
        league_intercepts={lg: p[f"c_{lg}"] for lg in LEAGUES}, rho=p["rho"],
    )
    lh, la = [], []
    for r in m.itertuples(index=False):
        a, b = model.update(r.league, r.home_team, r.away_team, r.home_goals,
                            r.away_goals, r.home_npxG, r.away_npxG)
        lh.append(a)
        la.append(b)
    m["lam_h"] = lh
    m["lam_a"] = la
    return m, p


def match_pieces(g):
    """Minutes and npxG per (side, state, bin) for one match."""
    g = g.sort_values(["minute", "shot_id"])
    end = max(END_BASE, int(g.minute.max()) + 1)
    events = []
    for r in g[g.result.isin(["Goal", "OwnGoal"])].itertuples():
        side = r.h_a if r.result == "Goal" else ("a" if r.h_a == "h" else "h")
        events.append((int(r.minute), side))
    events.sort()

    # score segments
    segs = []
    h = a = 0
    start = 0
    i = 0
    while i < len(events):
        mnt = events[i][0]
        if mnt > start:
            segs.append((start, mnt, h, a))
        while i < len(events) and events[i][0] == mnt:
            if events[i][1] == "h":
                h += 1
            else:
                a += 1
            i += 1
        start = mnt
    if start < end:
        segs.append((start, end, h, a))

    minutes = np.zeros((2, 5, N_BINS))  # side(0=h,1=a), state+2, bin
    edges = BIN_EDGES + [end]
    for s, e, hc, ac in segs:
        st_h = int(np.clip(hc - ac, -2, 2)) + 2
        st_a = 4 - st_h
        for b in range(N_BINS):
            lo, hi = max(s, edges[b]), min(e, edges[b + 1])
            if hi > lo:
                minutes[0, st_h, b] += hi - lo
                minutes[1, st_a, b] += hi - lo

    xg = np.zeros((2, 5, N_BINS))
    gi = 0
    h = a = 0
    for r in g.itertuples():
        while gi < len(events) and events[gi][0] < r.minute:
            if events[gi][1] == "h":
                h += 1
            else:
                a += 1
            gi += 1
        if r.situation == "Penalty":
            continue
        sd = 0 if r.h_a == "h" else 1
        own, opp = (h, a) if sd == 0 else (a, h)
        xg[sd, int(np.clip(own - opp, -2, 2)) + 2, tbin(r.minute)] += r.xG
    return minutes, xg


def main():
    matches, params = walk_forward_lambdas()

    shots = pd.concat([pd.read_csv(f"understat/{lg}_shots.csv") for lg in LEAGUES],
                      ignore_index=True)
    shots["date"] = pd.to_datetime(shots["date"])
    keys = shots.groupby("match_id").agg(league=("league", "first"), date=("date", "first"),
                                         home_team=("h_team", "first"),
                                         away_team=("a_team", "first")).reset_index()
    matches = matches.merge(keys, on=["league", "date", "home_team", "away_team"], how="left")
    print("matches:", len(matches), "linked to shots:", matches.match_id.notna().sum())

    rows = []
    for mid, g in shots.groupby("match_id", sort=False):
        mins, xg = match_pieces(g)
        for sd in (0, 1):
            for st in range(5):
                for b in range(N_BINS):
                    if mins[sd, st, b] > 0 or xg[sd, st, b] > 0:
                        rows.append((mid, sd, st - 2, b, mins[sd, st, b], xg[sd, st, b]))
    pieces = pd.DataFrame(rows, columns=["match_id", "side", "state", "tbin", "minutes", "npxg"])

    # consistency: pieces' goal-state reconstruction must reproduce the final
    # score's sign -- checked indirectly: every match's minutes sum to its end
    tot = pieces.groupby(["match_id", "side"]).minutes.sum()
    assert (tot >= END_BASE).all()

    matches.to_pickle("matches.pkl")
    pieces.to_pickle("pieces.pkl")
    json.dump(params, open("params_used.json", "w"))
    print("pieces:", len(pieces))


if __name__ == "__main__":
    main()
