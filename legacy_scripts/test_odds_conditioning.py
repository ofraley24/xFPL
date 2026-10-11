#!/usr/bin/env python3
"""
Does expected game state shift the minutes distributions?

The argument for conditioning on two-way odds is that managers substitute
according to game state: a side cruising rests its starters, a side chasing
throws on attackers. Both are reachable from pre-kickoff information, so if
the effect is real it is free signal.

Before scraping odds from football-data.co.uk, measure the effect with a
proxy already in hand: the walk-forward model's team lambdas (lam, mu). They
are strictly pre-kickoff, cover every match, and give both

    supremacy = lam - mu   (how one-sided the match is expected to be)
    total     = lam + mu   (how open it is expected to be)

If minutes barely move across the range of these, real odds will not rescue
the idea and the scrape is not worth doing. If they move a lot, it is worth
getting the market's version rather than the model's.
"""
import numpy as np
import pandas as pd

lu = pd.read_csv("minutes/lineups_with_era.csv")
lu["date"] = pd.to_datetime(lu["date"]).dt.date

wf = pd.read_csv("walk_forward_predictions.csv", parse_dates=["date"])
wf = wf[wf.league == "EPL"].copy()
wf["date"] = wf.date.dt.date

# walk-forward uses Understat team names; lineups carry team_us for exactly this
key = wf.set_index(["date", "home_team"])[["lam", "mu", "away_team"]]

lu = lu[lu.team_us.notna()].copy()
home_us = lu[["game_id", "date", "home_team", "team_us", "is_home"]]
hmap = (home_us[home_us.is_home].drop_duplicates("game_id")
        .set_index("game_id")["team_us"].to_dict())
lu["home_us"] = lu.game_id.map(hmap)

m = lu.merge(wf[["date", "home_team", "lam", "mu"]],
             left_on=["date", "home_us"], right_on=["date", "home_team"],
             how="left", suffixes=("", "_wf"))
print(f"rows {len(m):,}, with lambdas {m.lam.notna().mean():.1%}")
m = m[m.lam.notna()].copy()

# orient to the player's own team
m["own_lam"] = np.where(m.is_home, m.lam, m.mu)
m["opp_lam"] = np.where(m.is_home, m.mu, m.lam)
m["supremacy"] = m.own_lam - m.opp_lam
m["total"] = m.own_lam + m.opp_lam

m["sup_q"] = pd.qcut(m.supremacy, 5, labels=["heavy dog", "dog", "even",
                                             "fav", "heavy fav"])
m["tot_q"] = pd.qcut(m.total, 5, labels=["Q1 closed", "Q2", "Q3", "Q4",
                                         "Q5 open"])

bench = m[~m.is_starter]
start = m[m.is_starter]

print()
print("=" * 70)
print("P(appears | benched)  by expected SUPREMACY")
print("=" * 70)
t = bench.groupby(["era", "sup_q"], observed=True).apply(
    lambda d: pd.Series({"n": len(d), "p_appear": (d.minutes_played > 0).mean(),
                         "E_min": d.minutes_played.mean()}), include_groups=False)
print(t.round(3).to_string())

print()
print("=" * 70)
print("E[minutes | started]  by expected SUPREMACY  (outfield only)")
print("=" * 70)
s = start[start.pos_b != "GK"]
t2 = s.groupby(["era", "sup_q"], observed=True).apply(
    lambda d: pd.Series({"n": len(d), "E_min": d.minutes_played.mean(),
                         "P_full90": (d.minutes_played >= 90).mean()}),
    include_groups=False)
print(t2.round(3).to_string())

print()
print("=" * 70)
print("SPREAD ACROSS SUPREMACY QUINTILES (the size of the effect)")
print("=" * 70)
for era, g in bench.groupby("era"):
    p = g.groupby("sup_q", observed=True).apply(
        lambda d: (d.minutes_played > 0).mean(), include_groups=False)
    print(f"  P(appear|benched)  {era:<16} "
          f"min {p.min():.3f}  max {p.max():.3f}  spread {p.max()-p.min():.3f}")
for era, g in s.groupby("era"):
    p = g.groupby("sup_q", observed=True).apply(
        lambda d: d.minutes_played.mean(), include_groups=False)
    print(f"  E[min|started]     {era:<16} "
          f"min {p.min():.1f}   max {p.max():.1f}   spread {p.max()-p.min():.1f}")

print()
print("=" * 70)
print("BY POSITION x SUPREMACY  (5sub era, the one that matters now)")
print("=" * 70)
b5 = bench[bench.era == "5sub"]
piv = b5.pivot_table(index="pos_b", columns="sup_q", observed=True,
                     values="minutes_played",
                     aggfunc=lambda x: (x > 0).mean())
print("P(appears | benched):")
print(piv.round(3).to_string())

s5 = s[s.era == "5sub"]
piv2 = s5.pivot_table(index="pos_b", columns="sup_q", observed=True,
                      values="minutes_played", aggfunc="mean")
print("\nE[minutes | started]:")
print(piv2.round(1).to_string())

print()
print("=" * 70)
print("ALSO: match TOTAL (open vs closed games)")
print("=" * 70)
print("P(appears | benched) by total quintile, 5sub era:")
print(b5.groupby("tot_q", observed=True).apply(
    lambda d: (d.minutes_played > 0).mean(), include_groups=False).round(3).to_string())
