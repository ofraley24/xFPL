#!/usr/bin/env python3
"""
PROBE: fetch one league-season of lineups and report exactly what comes back.

Purpose. The denominator leak (see denominator-leak.md) exists because
Understat records only players who APPEARED, so the projection pool is a
post-kickoff fact. Fixing it needs the named matchday squad INCLUDING unused
substitutes. soccerdata/FBref should have that — but I cannot reach FBref or
install soccerdata from my sandbox, so I have not verified the schema.

This script is deliberately small: one league, one season, ~380 matches. It
prints the columns, dtypes and a worked example, and saves the raw frame. Run
it, paste me the output, and I will write the full multi-league pull against
the real schema rather than a guessed one.

    pip install soccerdata
    python3 fetch_lineups_probe.py

Output: ~/Downloads/betfair_paper/lineups/probe_ENG_2324.parquet (+ .csv)
"""
import os
import sys
import traceback

OUT = os.path.expanduser("~/Downloads/betfair_paper/lineups")
os.makedirs(OUT, exist_ok=True)

try:
    import soccerdata as sd
except ImportError:
    sys.exit("soccerdata not installed.  pip install soccerdata")

import pandas as pd

pd.set_option("display.width", 200)
pd.set_option("display.max_columns", 50)

LEAGUE = "ENG-Premier League"
SEASON = "2324"          # a completed season, so the data is stable

print(f"soccerdata {getattr(sd, '__version__', '?')}")
print(f"fetching lineups: {LEAGUE} {SEASON}")
print("(FBref rate-limits; soccerdata inserts delays, so this takes a while.)\n")

fb = sd.FBref(leagues=LEAGUE, seasons=SEASON)

# --- the lineup table is the one that should carry unused subs ------------
try:
    lu = fb.read_lineup()
except Exception:
    print("read_lineup() failed:\n")
    traceback.print_exc()
    print("\nAvailable read_* methods on this FBref reader:")
    print([m for m in dir(fb) if m.startswith("read_")])
    sys.exit(1)

print("=" * 78)
print("SCHEMA")
print("=" * 78)
print(f"shape: {lu.shape}")
print(f"index names : {lu.index.names}")
print(f"columns     : {list(lu.columns)}")
print("\ndtypes:")
print(lu.dtypes.to_string())

print("\n" + "=" * 78)
print("FIRST 25 ROWS")
print("=" * 78)
print(lu.head(25).to_string())

print("\n" + "=" * 78)
print("THE CRITICAL QUESTION: are UNUSED SUBS present?")
print("=" * 78)
flat = lu.reset_index()
# look for whatever column encodes minutes and starter status
mins_col = next((c for c in flat.columns
                 if c.lower() in ("minutes", "minutes_played", "min", "mp")), None)
start_col = next((c for c in flat.columns
                  if "start" in c.lower()), None)
print(f"detected minutes column : {mins_col}")
print(f"detected starter column : {start_col}")

if mins_col:
    z = flat[flat[mins_col].fillna(0) == 0]
    print(f"\nrows with ZERO minutes: {len(z):,} of {len(flat):,} ({len(z)/len(flat):.1%})")
    print("-> if this is roughly 5-9 per team per match, unused subs ARE included,")
    print("   which is exactly what we need to rebuild the denominator.")
    if start_col:
        print(f"\ncross-tab of starter status vs zero-minutes:")
        print(pd.crosstab(flat[start_col], flat[mins_col].fillna(0) == 0))
    gcol = next((c for c in flat.columns if c.lower() in ("game", "match", "game_id")), None)
    tcol = next((c for c in flat.columns if c.lower() == "team"), None)
    if gcol and tcol:
        per = flat.groupby([gcol, tcol]).size()
        perz = z.groupby([gcol, tcol]).size()
        print(f"\nplayers listed per team-match : mean {per.mean():.1f} "
              f"(min {per.min()}, max {per.max()})")
        print(f"zero-minute players per team-match: mean {perz.mean():.1f}")
        print("\nONE WORKED EXAMPLE (a single team's full named squad):")
        k = per.index[0]
        ex = flat[(flat[gcol] == k[0]) & (flat[tcol] == k[1])]
        cols = [c for c in [tcol, "player", start_col, mins_col, "position"] if c and c in ex.columns]
        print(ex[cols].to_string(index=False))

lu.to_parquet(f"{OUT}/probe_ENG_2324.parquet")
flat.to_csv(f"{OUT}/probe_ENG_2324.csv", index=False)
print(f"\nsaved -> {OUT}/probe_ENG_2324.parquet and .csv")

# --- also probe substitution events, useful for minutes-on-pitch ----------
print("\n" + "=" * 78)
print("SUBSTITUTION / EVENT DATA (optional, for exact minutes)")
print("=" * 78)
for meth in ("read_events", "read_shot_events"):
    if hasattr(fb, meth):
        print(f"  {meth}() exists on this reader")
print("  other read_* methods:", [m for m in dir(fb) if m.startswith("read_")])
