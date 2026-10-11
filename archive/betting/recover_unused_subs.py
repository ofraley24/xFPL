#!/usr/bin/env python3
"""
Recover market prices for UNUSED SUBSTITUTES, and settle the lay question.

WHY THESE ROWS WERE MISSING. scorer_timeline_joined.csv was built by
matching Betfair runners to UNDERSTAT players, and Understat has no row for
a player who never came on. So the 17,094 unmatched runners in the raw
timeline are overwhelmingly the unused subs -- the exact population that
leakage-audit.md identified as invisible, and the exact population the lay
strategy's honest sample requires.

FBref team sheets name all ~20 per side, so matching runners against THEM
instead of Understat recovers the missing rows.

WHAT THIS SETTLES. lineup-value.md reported laying benched key attackers at
+46% and said: "I do not think this is real... a frozen price is not a price
you can bet at", with the decisive test being per-runner price AGE. That
test can now be run, on the honest sample, with both halves present:

  - does the edge survive when unused subs are included?
  - are benched runners' prices stale at T-45, i.e. unbettable?
"""
import re
import unicodedata
from difflib import SequenceMatcher

import numpy as np
import pandas as pd

CW = "/home/claude/work/crosswalk"
COMMISSION = 0.05
DEVIG = 2.484 / 2.833
rng = np.random.default_rng(0)


def norm(s):
    if not isinstance(s, str):
        return ""
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-z ]", " ", s.lower().replace("-", " ").replace("'", ""))
    return " ".join(s.split())


def score(a, b):
    na, nb = norm(a), norm(b)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    ta, tb = na.split(), nb.split()
    s = SequenceMatcher(None, na, nb).ratio()
    if ta[-1] == tb[-1]:
        s = max(s, 0.88)
    if set(ta) <= set(tb) or set(tb) <= set(ta):
        s = max(s, 0.84)
    return s


def boot(vals, groups, n=2000):
    g = pd.Series(vals).groupby(groups)
    sums, cnts = g.sum().values, g.count().values
    idx = np.arange(len(sums))
    out = []
    for _ in range(n):
        s = rng.choice(idx, len(idx), replace=True)
        c = cnts[s].sum()
        out.append(sums[s].sum() / c if c else np.nan)
    return np.nanpercentile(out, [2.5, 97.5])


def main():
    raw = pd.read_csv("betfair_scorer_timeline.csv")
    jn = pd.read_csv("scorer_timeline_joined.csv")
    ev2mid = (jn[["betfair_event_name", "event_date", "match_id"]]
              .dropna().drop_duplicates(["betfair_event_name", "event_date"]))
    raw = raw.merge(ev2mid, on=["betfair_event_name", "event_date"], how="inner")
    raw["match_id"] = raw.match_id.astype(int)
    print(f"raw EPL-matched runner rows: {len(raw):,} "
          f"across {raw.match_id.nunique():,} matches")

    lu = pd.read_csv(f"{CW}/lineups_resolved.csv")
    lu = lu[lu.match_id.notna()].copy()
    lu["match_id"] = lu.match_id.astype(int)
    lu = lu[lu.match_id.isin(set(raw.match_id))]
    print(f"team-sheet rows in those matches: {len(lu):,}")

    # --- match runners to the NAMED SQUAD, within match
    out = []
    for mid, rg in raw.groupby("match_id"):
        sq = lu[lu.match_id == mid]
        if len(sq) == 0:
            continue
        cands = list(sq.itertuples())
        used = set()
        for r in rg.itertuples():
            best, bs = None, 0.0
            for c in cands:
                if c.Index in used:
                    continue
                s = score(r.runner_name, c.player)
                if s > bs:
                    best, bs = c, s
            if best is not None and bs >= 0.80:
                used.add(best.Index)
                out.append({"match_id": mid, "runner_name": r.runner_name,
                            "player": best.player, "player_id": best.player_id,
                            "is_starter": bool(best.is_starter),
                            "minutes_played": best.minutes_played,
                            "p_t45": r.p_t45, "p_t0": r.p_t0,
                            "age_t45": r.age_t45, "age_t0": r.age_t0,
                            "p_t90": r.p_t90, "age_t90": r.age_t90,
                            "match_score": bs})
    M = pd.DataFrame(out)
    print(f"\nmatched runners to team sheets: {len(M):,} "
          f"({len(M)/len(raw):.1%} of runner rows)")

    unused = M[M.minutes_played == 0]
    print(f"  of which UNUSED SUBS (0 minutes): {len(unused):,}  "
          f"<- invisible to every previous backtest")
    print(f"  benched and appeared            : "
          f"{len(M[(~M.is_starter) & (M.minutes_played > 0)]):,}")
    print(f"  starters                        : {len(M[M.is_starter]):,}")

    # outcome
    us = pd.read_csv("/mnt/user-data/uploads/Betting model data/understat/"
                     "EPL_player_match_stats.csv",
                     usecols=["match_id", "player_id", "goals"])
    us["scored"] = (us.goals > 0).astype(int)
    M = M.merge(us[["match_id", "player_id", "scored"]].drop_duplicates(
        ["match_id", "player_id"]), on=["match_id", "player_id"], how="left")
    M["scored"] = M.scored.fillna(0).astype(int)
    assert unused.shape[0] == 0 or M[M.minutes_played == 0].scored.sum() == 0

    # ---------------------------------------------------------------- staleness
    print()
    print("=" * 76)
    print("1.  PRICE STALENESS AT T-45  (lineup-value.md's decisive test)")
    print("=" * 76)
    print("  team sheets publish ~T-60. A benched runner whose price has not")
    print("  traded since is not a price you can actually bet at.")
    print()
    M["grp"] = np.where(M.is_starter, "starter",
                        np.where(M.minutes_played > 0, "bench, came on",
                                 "bench, UNUSED"))
    st = M[M.p_t45.notna()].groupby("grp").agg(
        n=("age_t45", "size"), median_age=("age_t45", "median"),
        p75_age=("age_t45", lambda s: s.quantile(.75)),
        share_over_60min=("age_t45", lambda s: (s > 60).mean()),
        has_t45=("p_t45", lambda s: s.notna().mean()))
    print(st.round(3).to_string())
    print()
    cov = M.groupby("grp").p_t45.apply(lambda s: s.notna().mean())
    print("  share of runners that HAVE a T-45 price at all:")
    print(cov.round(3).to_string())

    # ------------------------------------------------------------------ the lay
    print()
    print("=" * 76)
    print("2.  LAYING BENCHED PLAYERS -- conditioned vs honest sample")
    print("=" * 76)
    lay = M[M.p_t45.notna() & (M.p_t45 > 1.01)].copy()
    lay["p_mkt"] = (1.0 / lay.p_t45) * DEVIG
    bench = lay[~lay.is_starter]

    def run(sub, label):
        if len(sub) < 30:
            print(f"  {label:<44} too few ({len(sub)})")
            return
        ret = np.where(sub.scored == 1, -(sub.p_t45 - 1), 1.0 * (1 - COMMISSION))
        lo, hi = boot(ret, sub.match_id.values)
        print(f"  {label:<44}n={len(sub):>6,}  mkt {sub.p_mkt.mean():.4f}  "
              f"act {sub.scored.mean():.4f}  ROI {ret.mean():+7.2%} "
              f"[{lo:+.2%}, {hi:+.2%}]")

    run(bench[bench.minutes_played > 0], "CONDITIONED: benched who came on")
    run(bench, "HONEST: all named bench (incl. unused)")
    print()
    print("  the conditioned sample is what every previous backtest measured.")
    print("  laying a player who never appears cannot lose, so adding those")
    print("  rows can only raise the ROI -- the question is by how much, and")
    print("  whether the price was real.")

    print()
    print("  restricted to FRESH prices only (age <= 15 min at T-45):")
    fresh = bench[bench.age_t45 <= 15]
    run(fresh[fresh.minutes_played > 0], "  fresh, conditioned")
    run(fresh, "  fresh, honest")

    print()
    print("=" * 76)
    print("3.  DID BENCHED RUNNERS' PRICES ACTUALLY MOVE ON THE TEAM SHEET?")
    print("=" * 76)
    mv = M[M.p_t90.notna() & M.p_t45.notna()].copy()
    mv["move"] = mv.p_t45 / mv.p_t90 - 1.0
    g = mv.groupby("grp").agg(n=("move", "size"), median_move=("move", "median"),
                              mean_move=("move", "mean"),
                              share_unchanged=("move", lambda s: (s.abs() < 1e-9).mean()))
    print(g.round(4).to_string())
    print()
    print("  T-90 is before team sheets, T-45 after. If benched runners drift")
    print("  out (positive move) the market IS repricing them; if the price is")
    print("  identical the runner never traded and the edge is an artifact.")

    M.to_csv("unused_sub_prices.csv", index=False)
    print("\nsaved -> unused_sub_prices.csv")


if __name__ == "__main__":
    main()
