#!/usr/bin/env python3
"""
Pull FPL per-gameweek player data from the vaastav/Fantasy-Premier-League
GitHub repo. Stdlib only -- no pip install needed.

Each season's merged_gw.csv has one row per player per gameweek, including
players who did NOT play (minutes=0, starts=0). This is a superset of
Understat's appearance-only data: it also includes players who were an
unused sub / out of the squad for EVERY gameweek in the window, which the
Understat-based denominator fix in DENOMINATOR_LEAK.md explicitly could not
reach (see "qualification 1" in that doc).

It does NOT give a true team-sheet (can't distinguish "named on bench,
unused" from "not in the 20-man squad at all") -- that distinction still
isn't available anywhere for free. But it fixes the specific gap noted
above, and it's a much larger and more complete player pool than Understat.

Usage:
    python3 fetch_fpl_gw_data.py
    python3 fetch_fpl_gw_data.py --seasons 2021-22,2022-23,2023-24
"""
import argparse
import csv
import io
import os
import sys
import time
import urllib.request

OUT = os.path.expanduser("~/Downloads/betfair_paper/fpl_gw")
BASE = "https://raw.githubusercontent.com/vaastav/Fantasy-Premier-League/master/data"
DEFAULT_SEASONS = ["2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25"]


def fetch(url, tries=3):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=30) as r:
                return r.read().decode("utf-8", errors="replace")
        except Exception as e:
            if i == tries - 1:
                raise
            print(f"  retry ({e})")
            time.sleep(2)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seasons", default=",".join(DEFAULT_SEASONS))
    args = ap.parse_args()
    seasons = args.seasons.split(",")

    os.makedirs(OUT, exist_ok=True)
    print(f"output dir: {OUT}\n")

    for season in seasons:
        url = f"{BASE}/{season}/gws/merged_gw.csv"
        print(f"fetching {season} ...")
        try:
            text = fetch(url)
        except Exception as e:
            print(f"  FAILED: {e}\n")
            continue

        outfile = os.path.join(OUT, f"merged_gw_{season}.csv")
        with open(outfile, "w", encoding="utf-8") as f:
            f.write(text)

        rows = list(csv.DictReader(io.StringIO(text)))
        mins_col = "minutes" if rows and "minutes" in rows[0] else None
        zero = sum(1 for r in rows if mins_col and r[mins_col] in ("0", "0.0"))
        print(f"  saved -> {outfile}")
        print(f"  rows: {len(rows):,}   zero-minute rows: {zero:,} ({zero/len(rows):.1%})" if rows else "  (empty)")
        print()

    print("done. Next: point the de-leak script at these files instead of Understat's player_match_stats.")


if __name__ == "__main__":
    main()
