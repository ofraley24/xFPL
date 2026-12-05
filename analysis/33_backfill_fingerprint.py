#!/usr/bin/env python3
"""Add the tolerance-based training-data fingerprint (13_xp_model.frame_fingerprint) to a saved model.

Models saved before 2026-12-05 carry only bit-exact hashes (train_hash, train_hash_inputs), which differ between
machines in the last float bits (relative ~1e-15) although the data are the same. This reads the master table of the
machine the model was trained and checked on (--master), rebuilds the training rows exactly as 26_forecast does,
reports whether they reproduce the stored exact hash, and stores the fingerprint in the model file (the original is
kept as <model>.bak_<yyyymmdd>). Nothing else in the model changes.

    33_backfill_fingerprint.py --master <path to master.parquet> [--tag live] [--season 2026-27]
"""
import importlib.util
import pickle
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sp = importlib.util.spec_from_file_location("x13", ROOT / "analysis" / "13_xp_model.py")
X13 = importlib.util.module_from_spec(sp)
sp.loader.exec_module(X13)


def arg(name, default=None):
    a = sys.argv[1:]
    return a[a.index(name) + 1] if name in a else default


def training_rows(master, season):
    X13.OUT = Path(master).parent                      # X13.load reads OUT / "master.parquet"
    full = X13.load(season)
    return full[full.season < season]


def main():
    master, tag, season = arg("--master"), arg("--tag", "live"), arg("--season", "2026-27")
    if not master:
        sys.exit(__doc__)
    path = X13.model_path(tag, season)
    with open(path, "rb") as f:
        M = pickle.load(f)
    tr = training_rows(master, season).drop(columns=X13.ID_COLS, errors="ignore")
    exact = X13.frame_hash(tr) == M["train_hash_inputs"]
    print(f"{path.name}: {len(tr):,} training rows from {master}")
    print("bit-exact hash reproduced:", exact, "(False is expected on a different machine from the one that trained it)")
    fp = X13.frame_fingerprint(tr)
    if "train_fingerprint" in M:
        ok, why = X13.fingerprint_equal(M["train_fingerprint"], fp)
        print("model already has a fingerprint; matches this master:", ok, why)
        return
    bak = path.with_name(path.name + f".bak_{datetime.now(timezone.utc):%Y%m%d}")
    shutil.copy2(path, bak)
    M["train_fingerprint"] = fp
    M["train_fingerprint_note"] = (f"added {datetime.now(timezone.utc):%Y-%m-%d} from {Path(master).name} of the machine "
                                   f"that trained and checked this model; exact hash reproduced here: {exact}")
    with open(path, "wb") as f:
        pickle.dump(M, f, protocol=pickle.HIGHEST_PROTOCOL)
    print(f"fingerprint stored; original kept as {bak.name}")


if __name__ == "__main__":
    main()
