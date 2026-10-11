#!/usr/bin/env python3
"""
How many bets per gameweek, and what capital does that tie up?

A COVERAGE CORRECTION IS NEEDED. The backtest only sees starters who had a
usable T-45 price in the archive. A Premier League gameweek contains 10
matches and therefore 220 starters, but the archive does not quote all of
them, so counting selected bets per match in the backtest UNDERSTATES the
live rate. Both numbers are reported: what the backtest observed, and what
that implies at full coverage.

Gameweeks are the real ones, taken from the FBref schedule's week column,
not weekends inferred from dates -- midweek rounds and rearranged fixtures
would otherwise be miscounted.

Liability is reported alongside stake because it is the binding constraint:
at a mean lay price near 7 you risk roughly six units to win one, so the
capital a gameweek ties up is several times the notional stake.
"""
import glob
import json

import numpy as np
import pandas as pd

COMMISSION = 0.05
SPLIT = pd.Timestamp("2024-07-01")
rng = np.random.default_rng(404)


def main():
    d = pd.read_csv("starters_market_bias.csv")
    d["mdate"] = pd.to_datetime(d.mdate)
    cfg = json.load(open("lay_rule_smooth.json"))
    beta = np.array(cfg["beta"]); KN = np.array(cfg["knots_log_odds"])

    def basis(o):
        x = np.log(np.clip(o, 1.01, None))
        return np.column_stack([np.ones_like(x), x] +
                               [np.clip(x - k, 0, None) for k in KN])
    d["cut"] = np.exp(basis(d.p_t45.values) @ beta)
    d["sel"] = (d.xg_share < d.cut) & (d.p_t45 >= 3) & (d.p_t45 < 12)

    # real gameweek numbers from the schedule
    sch = pd.concat([pd.read_csv(f) for f in sorted(
        glob.glob("/mnt/user-data/uploads/Downloads/fbref_data/*/schedule.csv"))])
    sch["date"] = pd.to_datetime(sch["date"])
    cw = pd.read_csv("crosswalk/match_id_crosswalk.csv")
    cw = cw[cw.match_id.notna()]
    cw["match_id"] = cw.match_id.astype(int)
    gw = (sch[["game_id", "week", "season"]]
          .merge(cw[["game_id", "match_id"]], on="game_id", how="inner"))
    d = d.merge(gw[["match_id", "week", "season"]], on="match_id", how="left")
    V = d[(d.mdate >= SPLIT) & d.week.notna()].copy()
    V["gw_key"] = V.season.astype(int).astype(str) + "-W" + \
        V.week.astype(int).astype(str).str.zfill(2)
    print(f"validation rows with a gameweek: {len(V):,} across "
          f"{V.gw_key.nunique()} gameweeks, {V.match_id.nunique()} matches")

    # ---------------------------------------------------- coverage
    print()
    print("=" * 74)
    print("1.  PRICE COVERAGE  (why the raw count understates the live rate)")
    print("=" * 74)
    per_match = V.groupby("match_id").size()
    print(f"  starters with a usable T-45 price, per match: "
          f"mean {per_match.mean():.1f}, median {per_match.median():.0f}, "
          f"p10 {per_match.quantile(.1):.0f}, p90 {per_match.quantile(.9):.0f}")
    print(f"  a match has 22 starters, so coverage is "
          f"{per_match.mean()/22:.1%}")
    print(f"  of those priced, in the 3-12 odds window: "
          f"{((V.p_t45>=3)&(V.p_t45<12)).mean():.1%}")
    print(f"  selection rate among priced starters: {V.sel.mean():.1%}")

    # ---------------------------------------------------- per gameweek
    print()
    print("=" * 74)
    print("2.  BETS PER GAMEWEEK")
    print("=" * 74)
    g = V.groupby("gw_key").agg(
        matches=("match_id", "nunique"),
        priced=("sel", "size"),
        bets=("sel", "sum"))
    g["bets_per_match"] = g.bets / g.matches
    # scale to a full 10-match gameweek at full price coverage
    g["implied_full"] = g.bets_per_match * 10 * (22 / (g.priced / g.matches))
    full = g[g.matches >= 8]          # complete rounds only
    print(f"  complete gameweeks (>=8 matches): {len(full)}")
    print(f"\n  {'measure':<40}{'mean':>8}{'median':>9}{'p10':>7}{'p90':>7}{'max':>7}")
    for lab, s in (("bets observed per gameweek", full.bets),
                   ("bets per match", full.bets_per_match),
                   ("priced starters per gameweek", full.priced),
                   ("implied at full 22/match coverage", full.implied_full)):
        print(f"  {lab:<40}{s.mean():>8.1f}{s.median():>9.1f}"
              f"{s.quantile(.1):>7.1f}{s.quantile(.9):>7.1f}{s.max():>7.1f}")

    print(f"\n  HEADLINE: about {full.bets.mean():.0f} bets per gameweek as observed;")
    print(f"  roughly {full.implied_full.mean():.0f} if every starter were quoted.")

    print("\n  distribution of observed bets per gameweek:")
    vc = full.bets.value_counts().sort_index()
    for k, v in vc.items():
        print(f"    {int(k):>3} bets : {'#'*int(v)} ({v})")

    # ---------------------------------------------------- economics
    print()
    print("=" * 74)
    print("3.  WHAT A GAMEWEEK COSTS AND RETURNS  (1 unit staked per bet)")
    print("=" * 74)
    sel = V[V.sel].copy()
    sel["ret"] = np.where(sel.scored == 1, -(sel.p_t45 - 1), 1.0 * (1 - COMMISSION))
    sel["liab"] = sel.p_t45 - 1
    gwp = sel.groupby("gw_key").agg(bets=("ret", "size"), pnl=("ret", "sum"),
                                    liab=("liab", "sum"),
                                    max_liab=("liab", "max"))
    gwp = gwp[gwp.index.isin(full.index)]
    print(f"  {'measure':<34}{'mean':>9}{'median':>9}{'p10':>9}{'p90':>9}")
    for lab, s in (("P&L per gameweek (units)", gwp.pnl),
                   ("total liability at risk", gwp.liab),
                   ("largest single liability", gwp.max_liab)):
        print(f"  {lab:<34}{s.mean():>9.2f}{s.median():>9.2f}"
              f"{s.quantile(.1):>9.2f}{s.quantile(.9):>9.2f}")
    print(f"\n  losing gameweeks: {(gwp.pnl < 0).mean():.1%} "
          f"({int((gwp.pnl<0).sum())} of {len(gwp)})")
    print(f"  worst gameweek: {gwp.pnl.min():+.2f} units   "
          f"best: {gwp.pnl.max():+.2f} units")
    print(f"  mean P&L / mean liability = {gwp.pnl.mean()/gwp.liab.mean():+.2%}"
          f"  (return on capital at risk, per gameweek)")

    # a season's worth
    print()
    print("=" * 74)
    print("4.  SCALED TO A SEASON (38 gameweeks)")
    print("=" * 74)
    print(f"  bets           ~{full.bets.mean()*38:,.0f} observed  /  "
          f"~{full.implied_full.mean()*38:,.0f} at full coverage")
    print(f"  staked         ~{full.bets.mean()*38:,.0f} units")
    print(f"  expected P&L   ~{gwp.pnl.mean()*38:+,.1f} units "
          f"(at the validated +{sel.ret.mean():.1%} per stake)")
    print(f"  peak liability  ~{gwp.liab.quantile(.9):,.0f} units in a busy gameweek")

    # how long to know it is working
    print()
    print("=" * 74)
    print("5.  HOW LONG BEFORE YOU KNOW IT IS WORKING?")
    print("=" * 74)
    print("  bootstrap of cumulative P&L over n gameweeks, resampling whole")
    print("  gameweeks so within-week correlation is preserved:")
    print(f"  {'gameweeks':<12}{'median P&L':>12}{'P(profit)':>11}{'5th pct':>10}{'95th pct':>10}")
    pnls = gwp.pnl.values
    for n in (4, 10, 19, 38, 76):
        sims = np.array([rng.choice(pnls, n, replace=True).sum()
                         for _ in range(6000)])
        print(f"  {n:<12}{np.median(sims):>12.1f}{(sims>0).mean():>11.1%}"
              f"{np.percentile(sims,5):>10.1f}{np.percentile(sims,95):>10.1f}")
    print("\n  a single season is not enough to distinguish this edge from zero.")


if __name__ == "__main__":
    main()
