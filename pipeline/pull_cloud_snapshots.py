#!/usr/bin/env python3
"""Restore the FPL snapshots collected by GitHub Actions (github.com/ofraley24/xfpl-snapshots, private) into
data/raw/fpl_api/<UTC timestamp>/, in the layout 06_fetch_fpl_live.py writes. Existing snapshots are never touched.

The cloud collector takes the 08:00 UTC full, 20:00 UTC light and pre-deadline snapshots whether or not this
laptop is on; the API keeps no history of injury news, prices or ownership, so these cannot be fetched later.
Called by auto_refresh.py on every check (a git fetch, a second or two) and usable by hand:

    python pipeline/pull_cloud_snapshots.py [--quiet]

Never raises: a failure is logged and the caller carries on with the local snapshots.
"""
import gzip
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO_URL = "https://github.com/ofraley24/xfpl-snapshots.git"
CLONE = ROOT / "data" / "cloud_snapshots"
RAW = ROOT / "data" / "raw" / "fpl_api"


def git(*args):
    return subprocess.run(["git", "-C", str(CLONE), *args], check=True, capture_output=True, text=True, timeout=300).stdout


def pull():
    """Clone or update the snapshots repo. Returns the number of snapshots restored."""
    if not (CLONE / ".git").exists():
        CLONE.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--quiet", REPO_URL, str(CLONE)], check=True, capture_output=True, text=True, timeout=600)
    else:
        git("pull", "--quiet", "--ff-only")
    src = CLONE / "snapshots"
    n = 0
    if not src.exists():
        return 0
    for d in sorted(p for p in src.iterdir() if p.is_dir()):
        out = RAW / d.name
        if out.exists():
            continue
        tmp = RAW / (d.name + ".restoring")
        shutil.rmtree(tmp, ignore_errors=True)
        tmp.mkdir(parents=True)
        for name in ("bootstrap.json", "fixtures.json"):
            with gzip.open(d / f"{name}.gz", "rb") as f, open(tmp / name, "wb") as g:
                shutil.copyfileobj(f, g)
        if (d / "element_summaries.json.gz").exists():
            shutil.copy2(d / "element_summaries.json.gz", tmp / "element_summaries.json.gz")
        tmp.rename(out)                      # appears complete or not at all
        n += 1
    return n


def main():
    quiet = "--quiet" in sys.argv
    try:
        n = pull()
        if n or not quiet:
            print(f"cloud snapshots: {n} restored")
        return n
    except Exception as e:
        err = getattr(e, "stderr", "") or ""
        print(f"cloud snapshots: could not update ({e} {err.strip()[:200]})")
        return 0


if __name__ == "__main__":
    main()
