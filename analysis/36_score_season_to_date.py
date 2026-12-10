#!/usr/bin/env python3
"""Score the current season to date with the saved live model, for the method pages' evidence.

The live model (data/models/xp_model_live_<season>.pkl) was fitted on earlier seasons only. This predicts every
start of the season's finished gameweeks with it, from the same deadline-dated master table, exactly as
13_xp_model.py --live does for its test rows, but without refitting or saving the model (the live forecast
and its G4 fingerprint are untouched). It is a backtest made after the deadlines, like the GW1-6 test set:
it is not a forecast and goes neither into data/forecasts nor into the track record.

Output: data/analysis/xp_predictions_live_todate.parquet. A check compares the gameweeks also in the frozen
GW1-6 test file (xp_predictions_live.parquet), which it does not modify.

    36_score_season_to_date.py [--season 2026-27]
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sp = importlib.util.spec_from_file_location("x13", ROOT / "analysis" / "13_xp_model.py")
X13 = importlib.util.module_from_spec(sp)
sys.argv = sys.argv[:1] + [a for a in sys.argv[1:]]
sp.loader.exec_module(X13)
OUT = ROOT / "data" / "analysis"


def main():
    a = sys.argv[1:]
    season = a[a.index("--season") + 1] if "--season" in a else "2026-27"
    M = X13.load_model("live", season)
    d = X13.load(season)
    te = d[(d.season == season) & (d.started == 1)]
    print(f"{season}: {len(te):,} starts in gameweeks {sorted(te['round'].unique().tolist())}", flush=True)
    rng = np.random.default_rng(X13.SEED + 7 * int(season[:4]) + 1000)   # the --live run's simulation stream
    res, Fte, _ = X13.predict_rows(M, te, rng)
    R = pd.concat([te, Fte.add_prefix("feat_")], axis=1).join(res)
    R.to_parquet(OUT / "xp_predictions_live_todate.parquet", index=False)
    print("saved", len(R), "| mean xP", round(R.xp.mean(), 3), "| mean actual", round(R.total_points.mean(), 3))

    frozen = OUT / "xp_predictions_live.parquet"
    if frozen.exists():
        k = ["season", "fixture", "element"]
        F = pd.read_parquet(frozen, columns=k + ["xp", "total_points"])
        j = F.merge(R[k + ["xp", "total_points"]], on=k, suffixes=("_frozen", "_now"))
        print(f"check against the frozen GW1-6 file: {len(j):,} of {len(F):,} rows matched; "
              f"xP correlation {np.corrcoef(j.xp_frozen, j.xp_now)[0, 1]:.4f}, mean abs xP difference "
              f"{(j.xp_frozen - j.xp_now).abs().mean():.3f}, mean xP {j.xp_frozen.mean():.3f} vs {j.xp_now.mean():.3f}, "
              f"actual points equal: {(j.total_points_frozen == j.total_points_now).mean():.4f}")


if __name__ == "__main__":
    main()
