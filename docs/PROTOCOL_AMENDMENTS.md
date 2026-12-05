# Protocol amendments

Dated amendments to the research protocol (`PROTOCOL.md`, which is kept local and not in git). Changes are made here as dated entries, never as silent edits.

**2026-12-05: forecast gate G4 (training data unchanged) compares to float rounding, not bit-exactly.**
The pipeline moved from macOS to Windows (Python 3.10, same pinned packages). The time-decayed player features
(`L180_*`, `L365_f_*`, `L540_*`, 39 columns) come out different in the last bits on the new machine, relative
difference at most 1.5e-15 (machine precision), with every other value identical, so the bit-exact `train_hash`
no longer matched although the training data are the same. G4 now also accepts a tolerance fingerprint
(`13_xp_model.frame_fingerprint`): column names and order, row count, every non-float column exactly, and per
season and float column the count, NaN count, sum, sum of absolute values and a position-weighted sum, equal to
a relative 1e-11. The bit-exact hashes are still checked first and still saved with each model. The fingerprint was
added to the live 2026-27 model from the Mac's master table of 2026-11-26 (`analysis/33_backfill_fingerprint.py`;
original model file kept as `.bak_20261205`); models fitted from now on save it themselves. Detection limits,
measured: a change to a single value is caught from about 1e-6 relative, not at 1e-9; changes to rows, order,
columns and any non-float column are caught exactly. No model, coefficient or forecast was changed. The `started`
column is now written as int64 explicitly (it was 32-bit on Windows).

