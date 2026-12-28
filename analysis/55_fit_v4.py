#!/usr/bin/env python3
"""Fits model v4 (docs/MODEL_V4_PLAN.md) on the seasons before 2026-27 and exports it for the pinned environment. Research environment only:

    C:\\xfpl\\research-venv\\Scripts\\python.exe analysis/55_fit_v4.py net A|B       # squad networks (about 6 minutes each)
    C:\\xfpl\\research-venv\\Scripts\\python.exe analysis/55_fit_v4.py trees last|24 # availability models, needs the networks' out-of-season outputs
    C:\\xfpl\\research-venv\\Scripts\\python.exe analysis/55_fit_v4.py backtest last|24   # the same without 2025-26, to test the live inputs

Two versions, as frozen and tested: `last` (flags of the last snapshot 90 minutes or more before the deadline, network B told who is out)
and `24` (information a day old, network A without news). The research code is run unchanged, with the season to forecast set to 2026-27,
for which no result is read. Output: data/models_v4/net_<A|B>.npz, avail_<last|24>.npz + .json.
"""
import sys
CMD = sys.argv[1:] or ["help"]
if CMD[0] in ("trees", "backtest"):
    import lightgbm as lgb                         # before pandas, see docs/MODEL_V4.md
import hashlib
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RS, R, OUT = ROOT / "analysis" / "research", ROOT / "data" / "research", ROOT / "data" / "models_v4"
NEXT = 2026
NETS = {"A": ("96_squad_net.py", "sqn"), "B": ("100_squad_net2.py", "sqnB")}
LAB = {"last": ("99_avail_lab2.py", "B"), "24": ("102_avail_lab24.py", "A")}
PARAMS = ((16, 200, .05, 220, .6), (10, 300, .035, 380, .5), (8, 400, .05, 280, .4))        # 94_avail_lab.fit


def sha(f):
    return hashlib.sha256(f.read_bytes()).hexdigest()[:16]


def net(v):
    """The research script up to its last line (the one that scores the test season, which does not exist here)."""
    import numpy as np
    f = RS / NETS[v][0]
    src = f.read_text(encoding="utf-8").split("\np=predict(te)")[0]
    ep = {"A": 4, "B": 5}[v]                       # epochs used for the scored networks (data/research/sqn*.log)
    sys.argv = [str(f), str(NEXT), str(ep), "6"]
    g = {"__file__": str(f), "__name__": "net"}
    exec(compile(src, str(f), "exec"), g)
    assert len(g["te"]) == 0 and int(g["M"].season.max()) < NEXT
    np.savez(OUT / f"net_{v}.npz", **{k: x.numpy() for k, x in g["net"].state_dict().items()})
    json.dump({"source": NETS[v][0], "sha": sha(f), "epochs": ep, "matches": int(len(g["tr"])), "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")},
              open(OUT / f"net_{v}.json", "w"), indent=1)


def lab(hz):
    sp = importlib.util.spec_from_file_location("lab_" + hz, RS / LAB[hz][0])
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


def design(hz):
    m = lab(hz)
    d = m.data(True)
    q = "q" + LAB[hz][1].lower() + "_"
    return m, d, m.A.cols(d, "both") + [c for c in d if c.startswith(q)]


def pack(models):
    """LightGBM trees as flat arrays: feature (-1 = leaf), threshold, left, right, value, missing rule, default side; one root per tree."""
    import numpy as np
    A = {k: [] for k in ("feat", "thr", "left", "right", "val", "nan", "dleft")}
    roots, cls, w = [], [], []

    def walk(t):
        i = len(A["feat"])
        for k in A:
            A[k].append(0)
        if "leaf_value" in t:
            A["feat"][i], A["val"][i] = -1, t["leaf_value"]
            return i
        assert t["decision_type"] == "<=" and t["missing_type"] in ("None", "NaN")
        A["feat"][i], A["thr"][i], A["nan"][i], A["dleft"][i] = t["split_feature"], float(t["threshold"]), t["missing_type"] == "NaN", t["default_left"]
        A["left"][i] = walk(t["left_child"])
        A["right"][i] = walk(t["right_child"])
        return i
    for j, m in enumerate(models):
        for n, t in enumerate(m.booster_.dump_model()["tree_info"]):
            roots.append(walk(t["tree_structure"])); cls.append(n % 3); w.append(j)
    ty = {"feat": "int32", "thr": "float64", "left": "int32", "right": "int32", "val": "float64", "nan": "bool", "dleft": "bool"}
    return {**{k: np.array(v, ty[k]) for k, v in A.items()}, "roots": np.array(roots, "int32"), "cls": np.array(cls, "int8"), "model": np.array(w, "int8")}


def fit_trees(T, C, year):
    """94_avail_lab.fit with the frozen three-season half-life."""
    import numpy as np
    w = .5 ** ((year - 1 - T.season.str[:4].astype(int)) / 3.).to_numpy()
    return [lgb.LGBMClassifier(objective="multiclass", n_estimators=n, learning_rate=lr, num_leaves=lv, min_child_samples=ms, reg_lambda=5, colsample_bytree=ff, subsample=.8,
                               subsample_freq=1, max_bin=127, random_state=s, n_jobs=4, verbose=-1).fit(np.asarray(T[C], "float32"), np.asarray(T.y, "float32"), sample_weight=w)
            for s, (lv, ms, lr, n, ff) in zip((1, 2, 3), PARAMS)]


def trees(hz):
    import numpy as np
    _, d, C = design(hz)
    assert d.season.max() == "2025-26"
    M = fit_trees(d, C, NEXT)
    X = np.asarray(d[C].tail(4000), "float32")
    np.savez(OUT / f"avail_{hz}.npz", **pack(M))
    np.savez(OUT / f"avail_{hz}_check.npz", X=X, P=sum(m.predict_proba(X) for m in M) / 3)
    q = d[d.season >= "2023-24"]
    json.dump({"columns": C, "n_train": len(d), "source": LAB[hz][0], "sha": sha(RS / LAB[hz][0]), "x_hash": hashlib.sha256(np.asarray(d[C], "float32").tobytes()).hexdigest()[:16],
               "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
               "ref": {c: [float(q[c].isna().mean()), float(q[c].mean()), float(q[c].std())] for c in C}}, open(OUT / f"avail_{hz}.json", "w"), indent=1)
    print(hz, len(d), "rows", len(C), "inputs")


def backtest_models(hz):
    """The same models without 2025-26, for the test of the live inputs (analysis/57_forecast_v4.py check)."""
    import numpy as np
    _, d, C = design(hz)
    tr, q = d[d.season < "2025-26"], d[d.season == "2025-26"]
    M = fit_trees(tr, C, 2025)
    np.savez(OUT / f"avail_{hz}_to2024-25.npz", **pack(M))
    q[["season", "fixture", "element", "code", "round", "was_home", "position", "own", "y"] + C].to_parquet(OUT / f"check_design_{hz}.parquet", index=False)
    x = {"A": "sqn", "B": "sqnB"}[LAB[hz][1]]
    import torch
    s = torch.load(R / f"{x}_2025.pt")
    np.savez(OUT / f"net_{LAB[hz][1]}_to2024-25.npz", **{k: v.numpy() for k, v in s.items()})
    print("backtest models saved", hz)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    {"net": lambda: net(CMD[1]), "trees": lambda: trees(CMD[1]), "backtest": lambda: backtest_models(CMD[1])}.get(CMD[0], lambda: print(__doc__))()
