"""Check of the full-rank spline calibration (13_xp_model.cal_design without the redundant intercept).

Read-only: loads the saved models and the out-of-sample prediction pools, writes nothing to data/.
  1. rank of the spline design, old (intercept + cr) and new (cr only), on every saved model's pool
  2. the point calibration factor exp(f(li) - li): new refit vs the saved (old-basis) fit, on the pool and beyond it
  3. covariance: finite and sane, and equal to the saved one mapped onto the new basis (T cov T')
  4. the saved live model still takes the old 6-column path, bit for bit
  5. --sim: dev 2024-25 refit from the 2019-20..2023-24 pool, old vs new basis, simulated mean xP (a few minutes)

Run:  $env:PYTHONUTF8=1; .\\.venv\\Scripts\\python.exe analysis\\35_spline_calibration_check.py [--sim]
"""
import importlib.util
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm

ROOT = Path(__file__).resolve().parent.parent
sp = importlib.util.spec_from_file_location("x13", ROOT / "analysis" / "13_xp_model.py")
X13 = importlib.util.module_from_spec(sp)
sp.loader.exec_module(X13)
OUT = ROOT / "data" / "analysis"

COMP = {"goal_open": ("ehat_goal_open", "tgt_np_goals"), "assist": ("ehat_assist", "assists")}


def pool_for(tag, ts):
    """The calibration pool 13_xp_model.main used for this saved model (earlier OOS predictions, seasons < ts)."""
    files = {"dev": ["dev"], "sealed": ["dev"], "live": ["dev", "sealed"]}[tag]
    P = pd.concat([pd.read_parquet(OUT / f"xp_predictions_{f}.parquet") for f in files])
    return P[P.season < ts]


def old_fit(pool, comp_col, target):
    """The fit as committed before the change: intercept + cr (rank-deficient)."""
    p_ = pool[(pool[comp_col] > 0) & pool[target].notna()]
    li = np.log(p_[comp_col].to_numpy())
    B, _ = X13.cal_design(li, "spline", intercept=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        r = sm.GLM(p_[target].to_numpy(float), B, family=sm.families.Poisson()).fit()
    return {"kind": "spline", "params": np.asarray(r.params), "cov": np.asarray(r.cov_params()), "li_pool": li}


def T_map(k):
    """Old coefficients (a, b_1..b_k) -> new (b_j + a): the cr columns sum to 1, so a + C b = C (b + a 1)."""
    return np.hstack([np.ones((k, 1)), np.eye(k)])


def grid(li):
    lo, hi = li.min(), li.max()
    return np.exp(np.r_[np.linspace(lo - 2, lo, 50), np.quantile(li, np.linspace(0, 1, 201)), np.linspace(hi, hi + 1, 50)])


def factor(cal, idx):
    return np.exp(X13.calibration_basis(cal, idx) @ cal["params"] - np.log(np.clip(idx, 1e-6, None)))


def check_model(tag, ts):
    M = X13.load_model(tag, ts)
    if M.get("cal") is None:
        print(f"{tag} {ts}: no calibration")
        return
    pool = pool_for(tag, ts)
    for k, (cc, tg) in COMP.items():
        sv = M["cal"][k]
        new = X13.fit_calibration(pool, cc, tg, "spline")
        # the pool's log index matches the saved one up to log() rounding (Mac vs Windows libm)
        dli = np.abs(new["li_pool"] - sv["li_pool"]).max() if len(new["li_pool"]) == len(sv["li_pool"]) else np.inf
        B_old, _ = X13.cal_design(sv["li_pool"], "spline", intercept=True)
        B_new, _ = X13.cal_design(sv["li_pool"], "spline")
        assert np.allclose(B_old[:, 1:], B_new, rtol=0, atol=1e-14), "new basis is not the old one minus intercept"
        g = grid(sv["li_pool"])
        f_sv, f_new = factor(sv, g), factor(new, g)          # saved fit takes the legacy path (no "basis" key)
        rel = np.max(np.abs(f_new / f_sv - 1))
        T = T_map(B_new.shape[1])
        cov_map = T @ sv["cov"] @ T.T
        crel = np.max(np.abs(new["cov"] - cov_map)) / np.max(np.abs(new["cov"]))
        here = old_fit(pool, cc, tg)
        print(f"{tag} {ts} {k:9s}: pool rows {len(sv['li_pool']):,} max |li - saved| {dli:.0e}; "
              f"rank old {np.linalg.matrix_rank(B_old)}/{B_old.shape[1]}, new {np.linalg.matrix_rank(B_new)}/"
              f"{B_new.shape[1]}; factor max rel diff {rel:.1e}; "
              f"new |params| max {np.abs(new['params']).max():.2f}, cov diag max {np.diag(new['cov']).max():.3g}, "
              f"finite {np.isfinite(new['cov']).all()}, posdef {np.all(np.linalg.eigvalsh(new['cov']) > 0)}; "
              f"T cov_saved T' rel diff {crel:.1e}; old basis refit here |params| max {np.abs(here['params']).max():.3g}")
        assert dli < 1e-12 and rel < 1e-6 and np.isfinite(new["cov"]).all()


def check_live_unchanged():
    """The saved live model goes through the 6-column path, identical to the committed code (copied verbatim)."""
    from patsy import build_design_matrices, dmatrix

    def basis_before(cal, idx_new):
        li_new = np.log(np.clip(idx_new, 1e-6, None))
        li = cal["li_pool"]
        lo, hi = li.min(), li.max()
        kn = tuple(np.quantile(li, [0.5, 0.9, 0.98]))
        D = dmatrix(f"cr(x, knots={kn}, lower_bound={lo}, upper_bound={hi})", {"x": li}, return_type="matrix")
        xc = np.clip(li_new, lo, hi)
        B_new = np.asarray(build_design_matrices([D.design_info], {"x": xc})[0])
        h = 1e-3 * (hi - lo)
        at = lambda x: np.asarray(build_design_matrices([D.design_info], {"x": np.array([x])})[0])
        d_lo, d_hi = (at(lo + h) - at(lo)) / h, (at(hi) - at(hi - h)) / h
        return B_new + np.minimum(li_new - lo, 0)[:, None] * d_lo + np.maximum(li_new - hi, 0)[:, None] * d_hi

    M = X13.load_model("live", "2026-27")
    for k in COMP:
        cal = M["cal"][k]
        g = grid(cal["li_pool"])
        same = np.array_equal(X13.calibration_basis(cal, g), basis_before(cal, g))
        print(f"live 2026-27 {k:9s}: legacy basis bit-identical to committed code: {same}; params and cov are read "
              f"unchanged from the pickle, so predict_rows / simulate_fold see identical inputs")
        assert same
        # the alternative (convert the pickle onto the new basis): f's draw distribution is the same
        T = T_map(len(cal["params"]) - 1)
        Bn = X13.calibration_basis({**cal, "basis": "full_rank"}, g)
        Bo = X13.calibration_basis(cal, g)
        dm = np.max(np.abs(Bn @ (T @ cal["params"]) - Bo @ cal["params"]))
        dv = np.max(np.abs(np.einsum("ij,jk,ik->i", Bn, T @ cal["cov"] @ T.T, Bn)
                           - np.einsum("ij,jk,ik->i", Bo, cal["cov"], Bo)))
        print(f"    if converted instead: max |mean f diff| {dm:.1e}, max |var f diff| {dv:.1e} "
              f"(same distribution; only the random stream would shift)")


def sim_dev_2425():
    ts = "2024-25"
    pool = pool_for("dev", ts)
    M = X13.load_model("dev", ts)
    d = X13.load("2024-25")
    te = d[(d.season == ts) & (d.started == 1)]
    Pmin = np.load(OUT / "cache" / f"pmin_start_{ts}.npy")
    assert Pmin.shape[1] == len(te)
    cals = {"saved (Mac)": M["cal"],
            "old basis, refit here": {k: old_fit(pool, *COMP[k]) for k in COMP},
            "new basis, refit here": {k: X13.fit_calibration(pool, *COMP[k], "spline") for k in COMP}}
    for name, cal in cals.items():
        cal = {**cal, "n_pool": len(pool)}
        for k in COMP:
            print(f"  {name:22s} {k:9s}: |params| max {np.abs(cal[k]['params']).max():.3g}, "
                  f"cov diag max {np.diag(cal[k]['cov']).max():.3g}")
        rng = np.random.default_rng(X13.SEED + 7 * int(ts[:4]) + 1000)   # main()'s simulation stream
        res, _, _ = X13.predict_rows({**M, "cal": cal}, te, rng, Pmin)
        print(f"  {name:22s} mean xP {res.xp.mean():.3f}  (actual {te.total_points.mean():.3f})", flush=True)


if __name__ == "__main__":
    for tag, ts in [("dev", s) for s in ["2020-21", "2021-22", "2022-23", "2023-24", "2024-25"]] + \
                   [("sealed", "2025-26"), ("live", "2026-27")]:
        check_model(tag, ts)
    check_live_unchanged()
    if "--sim" in sys.argv:
        sim_dev_2425()
