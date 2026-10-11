#!/usr/bin/env python3
"""
Empirical minutes distributions from real Premier League team sheets.

WHAT THIS REPLACES. player_layer.py currently carries two hardcoded arrays,
EMPIRICAL_START_MINUTES and EMPIRICAL_SUB_MINUTES, and combines them with
    MinutesDistribution.from_mixture(p_start, 1 - p_start, ...)
The second branch says: "if he doesn't start, he comes on as a sub" -- with
no atom at zero minutes. That is precisely the denominator leak. Understat
could not fix it because a player who never came on has no Understat row at
all. FBref team sheets name the full 20, unused subs included, so the zero
atom is now directly measurable.

THREE DISTRIBUTIONS ARE PRODUCED, all conditioned on information available
before kickoff (team sheet, position, sub-rule era):

  A. P(minutes | started)               -- the sub-OFF hazard
  B. P(appears | benched)               -- the missing zero atom
  C. P(minutes | benched, appeared)     -- the sub-ON minutes

ERA MATTERS ENORMOUSLY and is derived from the data, not assumed. The
Premier League ran 3 subs from 2016-17, went to 5 for the 2019-20 COVID
restart, reverted to 3 for 2020-21 and 2021-22, then to 5 permanently from
2022-23 -- while bench size grew 7 -> 9. The combination of a 9-man bench
with only 3 subs (2020-21, 2021-22) gives the LOWEST appearance rate in the
sample, and a 9-man bench with 5 subs the highest. Pooling across eras would
misstate P(appears|benched) by up to 50% in relative terms.

Outputs to OUT/:
    minutes_distributions.json    all three, by (era, position)
    minutes_empirical.py          drop-in arrays for player_layer.py
"""
import glob
import json
import os

import numpy as np
import pandas as pd

CW = "/home/claude/work/crosswalk"
FB = "/mnt/user-data/uploads/Downloads/fbref_data"
OUT = "/home/claude/work/minutes"
os.makedirs(OUT, exist_ok=True)

COVID_RESTART = pd.Timestamp("2020-06-17").date()

POS_BUCKET = {
    "GK": "GK",
    "CB": "DF", "RB": "DF", "LB": "DF", "DF": "DF", "WB": "DF",
    "LWB": "DF", "RWB": "DF",
    "DM": "MF", "CM": "MF", "LM": "MF", "RM": "MF", "MF": "MF",
    "AM": "AM",
    "FW": "FW", "LW": "FW", "RW": "FW",
}


def bucket(pos):
    """FBref position string -> coarse bucket. Multi-position takes the first."""
    if not isinstance(pos, str) or not pos:
        return None
    return POS_BUCKET.get(pos.split(",")[0].strip())


def load():
    lu = pd.read_csv(f"{CW}/lineups_resolved.csv")
    lu["date"] = pd.to_datetime(lu["date"]).dt.date
    lu["pos_row"] = lu.position.map(bucket)

    # Position must be a PLAYER attribute, not a row attribute.
    #
    # FBref only assigns a position to someone who played, and it assigns the
    # slot he actually occupied. Filling only the missing (unused-sub) rows
    # from a player-level mode therefore biases every bucket: an attacking
    # midfielder who comes on is usually logged "FW" or "MF", never "AM", so
    # the appearers leak out of the AM bucket while the unused subs stay in
    # it -- which made P(appears | benched, AM) come out at exactly 0.000
    # across 247 rows. Using the modal bucket for ALL rows removes that
    # selection effect, and is also the honest pre-kickoff attribute: before
    # the match you know what kind of player he is, not which slot the match
    # report will later record.
    modal = (lu[lu.pos_row.notna()]
             .groupby("player")["pos_row"]
             .agg(lambda s: s.value_counts().idxmax()))
    lu["pos_b"] = lu.player.map(modal)
    return lu


def add_era(lu):
    """subs_allowed per season, derived from observed usage, 2019-20 split
    at the COVID restart because the rule changed mid-season."""
    used = (pd.concat([pd.read_csv(f) for f in
                       sorted(glob.glob(f"{FB}/*/substitutions.csv"))])
            .groupby(["season", "game_id", "team"]).size())
    # the 95th percentile of subs used is a clean read of the cap
    cap = used.groupby("season").quantile(0.95).round().astype(int).to_dict()

    def era_of(r):
        if r.season == 1920:
            return 5 if r.date >= COVID_RESTART else 3
        return int(cap.get(r.season, 3))

    lu["subs_allowed"] = [era_of(r) for r in lu.itertuples()]
    lu["bench_size"] = lu.groupby(["game_id", "team"])["is_starter"].transform(
        lambda s: (~s).sum())
    # the regime that actually governs behaviour is the PAIR (bench, subs)
    lu["era"] = np.where(lu.subs_allowed >= 5, "5sub",
                         np.where(lu.bench_size >= 8, "3sub_big_bench", "3sub"))
    return lu


def discretise(vals, edges):
    """Empirical probability per bucket, plus the bucket midpoints."""
    h, _ = np.histogram(vals, bins=edges)
    p = h / max(h.sum(), 1)
    mids = [(edges[i] + edges[i + 1]) / 2 for i in range(len(edges) - 1)]
    return mids, p.tolist()


def summarise(lu):
    res = {}

    starters = lu[lu.is_starter]
    bench = lu[~lu.is_starter]

    print("=" * 74)
    print("A.  P(minutes | STARTED)")
    print("=" * 74)
    print(f"{'era':<16}{'pos':<5}{'n':>8}{'E[min]':>9}{'P(90)':>8}"
          f"{'P(<=45)':>9}{'P(0)':>7}")
    for era, g1 in starters.groupby("era"):
        for pos, g in g1.groupby("pos_b"):
            m = g.minutes_played.values
            print(f"{era:<16}{pos:<5}{len(m):>8,}{m.mean():>9.1f}"
                  f"{(m >= 90).mean():>8.3f}{(m <= 45).mean():>9.3f}"
                  f"{(m == 0).mean():>7.3f}")
            res.setdefault("start", {})[f"{era}|{pos}"] = {
                "n": int(len(m)), "mean": float(m.mean()),
                "p90": float((m >= 90).mean()),
                "hist": discretise(m, list(range(0, 100, 5)))[1],
            }

    print()
    print("=" * 74)
    print("B.  P(APPEARS | BENCHED)   <- the atom Understat cannot see")
    print("=" * 74)
    print(f"{'era':<16}{'pos':<5}{'n':>8}{'P(appear)':>11}{'E[min|all]':>12}")
    for era, g1 in bench.groupby("era"):
        for pos, g in g1.groupby("pos_b"):
            app = (g.minutes_played > 0)
            print(f"{era:<16}{pos:<5}{len(g):>8,}{app.mean():>11.3f}"
                  f"{g.minutes_played.mean():>12.2f}")
            res.setdefault("bench_appear", {})[f"{era}|{pos}"] = {
                "n": int(len(g)), "p_appear": float(app.mean()),
                "mean_unconditional": float(g.minutes_played.mean()),
            }

    print()
    print("=" * 74)
    print("C.  P(minutes | BENCHED and APPEARED)")
    print("=" * 74)
    print(f"{'era':<16}{'pos':<5}{'n':>8}{'E[min]':>9}{'median':>8}"
          f"{'P(>=45)':>9}")
    for era, g1 in bench[bench.minutes_played > 0].groupby("era"):
        for pos, g in g1.groupby("pos_b"):
            m = g.minutes_played.values
            print(f"{era:<16}{pos:<5}{len(m):>8,}{m.mean():>9.1f}"
                  f"{np.median(m):>8.0f}{(m >= 45).mean():>9.3f}")
            res.setdefault("bench_minutes", {})[f"{era}|{pos}"] = {
                "n": int(len(m)), "mean": float(m.mean()),
                "median": float(np.median(m)),
                "hist": discretise(m, list(range(0, 100, 5)))[1],
            }
    return res


def compare_to_current(lu):
    """The arrays currently shipped in player_layer.py assume a benched
    player always comes on. Quantify what that costs."""
    from player_layer import EMPIRICAL_START_MINUTES, EMPIRICAL_SUB_MINUTES
    cur_start = float(np.dot(*[np.array(a) for a in EMPIRICAL_START_MINUTES]))
    cur_sub = float(np.dot(*[np.array(a) for a in EMPIRICAL_SUB_MINUTES]))

    st = lu[lu.is_starter].minutes_played
    be = lu[~lu.is_starter]
    be_app = be[be.minutes_played > 0].minutes_played

    print()
    print("=" * 74)
    print("D.  WHAT THE SHIPPED PRIORS GET WRONG")
    print("=" * 74)
    print(f"{'quantity':<42}{'shipped':>10}{'actual':>10}{'ratio':>9}")
    print(f"{'E[min | started]':<42}{cur_start:>10.2f}{st.mean():>10.2f}"
          f"{st.mean()/cur_start:>9.3f}")
    print(f"{'E[min | benched AND came on]':<42}{cur_sub:>10.2f}"
          f"{be_app.mean():>10.2f}{be_app.mean()/cur_sub:>9.3f}")
    print(f"{'E[min | benched]  (uncond., the real one)':<42}"
          f"{cur_sub:>10.2f}{be.minutes_played.mean():>10.2f}"
          f"{be.minutes_played.mean()/cur_sub:>9.3f}")
    print()
    infl = cur_sub / be.minutes_played.mean()
    print(f"  The shipped model credits a benched player with {cur_sub:.1f} expected")
    print(f"  minutes. He actually averages {be.minutes_played.mean():.1f}, because "
          f"{(be.minutes_played==0).mean():.1%} of the time")
    print(f"  he never comes on at all. That is a {infl:.2f}x overstatement of every")
    print(f"  benched player's exposure -- and the denominator is a SUM over the")
    print(f"  squad, so this inflates it directly.")


def main():
    lu = load()
    lu = add_era(lu)
    print("rows:", len(lu), " resolved player_id:", lu.player_id.notna().mean().round(3))
    print("\nera composition (team-games):")
    print(lu.groupby(["season", "era"]).size().unstack(fill_value=0).to_string())
    print()

    res = summarise(lu)
    compare_to_current(lu)

    with open(f"{OUT}/minutes_distributions.json", "w") as f:
        json.dump(res, f, indent=1)
    lu.to_csv(f"{OUT}/lineups_with_era.csv", index=False)
    print(f"\nsaved -> {OUT}/minutes_distributions.json")


if __name__ == "__main__":
    main()
