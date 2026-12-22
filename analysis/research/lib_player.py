"""Shared player-level research helpers. Reads only data/research/snap. dev() stops at 2024-25."""
import importlib.util, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import rankdata
ROOT = Path(__file__).resolve().parents[2]
S, R = ROOT / "data/research/snap", ROOT / "data/research"
DEV = ["2019-20", "2020-21", "2021-22", "2022-23", "2023-24", "2024-25"]
KEY = ["season", "fixture", "element"]


def mod(name, path):
    sp = importlib.util.spec_from_file_location(name, ROOT / path); m = importlib.util.module_from_spec(sp); sys.modules[name] = m; sp.loader.exec_module(m)
    return m


def master(maxs="2024-25"):
    f = R / "master_prep.parquet"
    if not f.exists():
        X13 = mod("x13", "analysis/13_xp_model.py")
        d = pd.read_parquet(S / "master.parquet"); d = d[d.season >= "2016-17"].reset_index(drop=True)
        real = pd.read_csv
        try:     # prepare() reads fixture scores from the live FPL table: give it the frozen one
            pd.read_csv = lambda p, **k: pd.read_parquet(S / "fpl_pm.parquet", columns=k["usecols"])
            d = X13.prepare(d)
        finally:
            pd.read_csv = real
        h = pd.read_parquet(S / "scorer.parquet")
        d.to_parquet(f, index=False)
    d = pd.read_parquet(f)
    return d[d.season <= maxs].reset_index(drop=True)


def metrics(df, col, y="total_points"):
    """Pooled RMSE/MAE and gameweek-mean Spearman, top-10, NDCG@15."""
    g = df.groupby(["season", "round"], sort=False)
    sp, t10, nd = [], [], []
    for _, x in g:
        p, a = x[col].to_numpy(), x[y].to_numpy(float)
        sp.append(np.corrcoef(rankdata(p), rankdata(a))[0, 1])
        o = np.argsort(-p, kind="stable"); t10.append(a[o[:10]].mean())
        rel = np.maximum(a, 0); disc = 1 / np.log2(np.arange(2, 17))
        nd.append((rel[o[:15]] * disc).sum() / (np.sort(rel)[::-1][:15] * disc).sum())
    e = df[col] - df[y]
    return {"rmse": np.sqrt((e ** 2).mean()), "mae": e.abs().mean(), "bias": e.mean(), "spear": np.mean(sp), "top10": np.mean(t10), "ndcg": np.mean(nd)}


def boot(df, a, b, y="total_points", n=1000, seed=0):
    """Gameweek-block bootstrap of MSE(a) - MSE(b): mean, 95% CI. Negative = a better."""
    d = (df[a] - df[y]) ** 2 - (df[b] - df[y]) ** 2
    g = d.groupby([df.season, df["round"]]).agg(["sum", "size"]).to_numpy()
    i = np.random.default_rng(seed).integers(0, len(g), (n, len(g)))
    v = g[i, 0].sum(1) / g[i, 1].sum(1)
    return d.mean(), *np.percentile(v, [2.5, 97.5])
