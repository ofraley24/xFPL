#!/usr/bin/env python3
"""Run the model_v1 fitting and Stage 4 scripts against a chosen data source.

The original scripts read and write relative to the working directory, so each
is run unchanged with cwd = data/interim/<source>/model_v1/ (which already holds
matches_unified.csv from step 03). Code under test is therefore byte-identical
to the code that produced the historical results. All steps are deterministic
(Nelder-Mead / L-BFGS, no random draws); SEED is exported for any future
stochastic step.

Order (each depends on the previous):
  fit_v1.py               in-sample hyperparameters   -> fitted_params_stage1.json
  rho_and_sanity.py       rho + walk-forward lambdas  -> walk_forward_predictions.csv, fitted_params_v1.json
  stage4_harness.py       train-only fit + OOS preds  -> stage4_{v1,alpha08}_*
  stage4_dc_benchmark.py  weighted-MLE DC benchmark   -> stage4_dc_mle_test_predictions.csv
  stage4_score.py         RPS / log-loss              -> stage4_summary.json

WARNING: walk_forward_predictions.csv uses hyperparameters fitted on ALL data.
It is for descriptive use (e.g. building player-level inputs), never for
out-of-sample evaluation; use the stage4_* outputs for that.
"""
import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import INTERIM, ROOT, SEED  # noqa: E402

STEPS = ["fit_v1.py", "rho_and_sanity.py", "stage4_harness.py",
         "stage4_dc_benchmark.py", "stage4_score.py"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", choices=["legacy", "merged"], required=True)
    ap.add_argument("--from-step", default=STEPS[0], choices=STEPS)
    args = ap.parse_args()
    cwd = INTERIM / args.source / "model_v1"
    env = {**os.environ, "PYTHONHASHSEED": str(SEED), "PYTHONUNBUFFERED": "1"}
    for step in STEPS[STEPS.index(args.from_step):]:
        t0 = time.time()
        log = cwd / f"{Path(step).stem}.log"
        print(f"[{args.source}] {step} ...", flush=True)
        with open(log, "w") as fh:
            r = subprocess.run([sys.executable, str(ROOT / "model_v1" / step)], cwd=cwd,
                               env=env, stdout=fh, stderr=subprocess.STDOUT)
        print(f"[{args.source}] {step} exit={r.returncode} {time.time()-t0:.0f}s -> {log}",
              flush=True)
        if r.returncode:
            sys.exit(r.returncode)


if __name__ == "__main__":
    main()
