#!/usr/bin/env python3
"""Single entry point: raw fetch -> merge -> clean -> validate -> match table -> model_v1.

    .venv/bin/python pipeline/run_all.py                 # everything, merged data
    .venv/bin/python pipeline/run_all.py --skip-fetch    # reuse the API cache
    .venv/bin/python pipeline/run_all.py --skip-model    # data layers only (fast)
    .venv/bin/python pipeline/run_all.py --reproduce     # also rerun the legacy-snapshot
                                                         # chain to check historical numbers

Step 04 (model fitting) takes several hours (about 17 s per pass, ~700 passes).
"""
import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = sys.executable


def run(*args):
    print("\n$", " ".join(str(a) for a in args), flush=True)
    subprocess.run([PY, *map(str, args)], check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-fetch", action="store_true")
    ap.add_argument("--skip-model", action="store_true")
    ap.add_argument("--reproduce", action="store_true")
    ap.add_argument("--seasons", nargs="+", default=["2026"])
    a = ap.parse_args()
    if not a.skip_fetch:
        run(HERE / "01_fetch_understat.py", "--seasons", *a.seasons)
    run(HERE / "02_merge_understat.py")
    run(HERE / "02b_clean_understat.py")
    run(HERE / "05_validate_data.py")
    sources = ["merged"] + (["legacy"] if a.reproduce else [])
    for s in sources:
        run(HERE / "03_build_matches.py", "--source", s)
        if not a.skip_model:
            run(HERE / "04_run_model_v1.py", "--source", s)


if __name__ == "__main__":
    main()
