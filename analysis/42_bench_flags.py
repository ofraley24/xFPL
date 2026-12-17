#!/usr/bin/env python3
"""FPL Bench-style scoring of the availability variants of 41_availability_flags.py (research, report only).

Points prediction per player-fixture: P(start) x xP|start + P(sub) x xP|sub, with xP|start and xP|sub from the
walk-forward full-xP backtest (data/analysis/full_xp/, 31_full_xp.py) and P(start), P(sub) from each variant after
team balance (data/analysis/availability_flags_predictions.parquet): A0 no flags, A apply_flags (live today),
B learned flags, C learned flags + transfers; plus 'known', the availability actually observed (ceiling).
Rows: development seasons 2021-22..2025-26, gameweeks with a snapshot about 24 h before the deadline (FPL Bench
collects within 24 h), player-gameweeks (double gameweeks summed). Players without a full-xP row (no minutes in their
previous 10 fixtures) are predicted 0, as are players missing from the snapshot.
Metrics as fplbench.com/methodology:
  * RMSE and MAE over players owned by >= 1% (snapshot ownership), mean of per-gameweek values;
  * Free Hit leaderboard: the 15-man squad (2/5/5/3, budget 100.0 at the snapshot's prices, <= 3 per team, XI with
    1 GK, >= 3 DEF, >= 1 FWD) maximising predicted points with FPL Bench's role multipliers, scored with FPL points,
    captain (vice if the captain plays 0 minutes) and automatic substitutions.
Output: docs/BENCH_FLAGS.md.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import Bounds, LinearConstraint, milp

ROOT = Path(__file__).resolve().parent.parent
OUT, DOCS = ROOT / "data" / "analysis", ROOT / "docs"
DEV = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]
T = 24
V = ["A0", "A", "B", "C", "known"]
MULT = {"cap": 2.0, "vice": 1.0322, "start": 1.0, "bgk": 0.0194, "b1": 0.2603, "b2": 0.0751, "b3": 0.0165}
POS = ["GKP", "DEF", "MID", "FWD"]
SQUAD = {"GKP": 2, "DEF": 5, "MID": 5, "FWD": 3}


def load():
    F = pd.read_parquet(OUT / "availability_flags_predictions.parquet")
    F = F[F.season.isin(DEV) & (F.target_h == T)]
    X = pd.concat([pd.read_parquet(OUT / "full_xp" / f"full_xp_{s}.parquet") for s in DEV], ignore_index=True)
    X = X[["season", "element", "fixture", "xp_start", "xp_sub"]]
    D = F.merge(X, on=["season", "element", "fixture"], how="left")
    D[["xp_start", "xp_sub"]] = D[["xp_start", "xp_sub"]].fillna(0.0)
    D["known_start"] = (D.cls == 1).astype(float)
    D["known_sub"] = (D.cls == 2).astype(float)
    for v in V:
        s, b = (f"{v}b_start", f"{v}b_sub") if v != "known" else ("known_start", "known_sub")
        D[f"pts_{v}"] = D[s] * D.xp_start + D[b] * D.xp_sub
    # actual points, minutes, team, from the FPL table (per fixture); price and ownership from the snapshot
    pm = pd.read_csv(ROOT / "data" / "fpl" / "fpl_player_match.csv",
                     usecols=["season", "element", "fixture", "round", "total_points", "minutes", "team_id"])
    pm = pm[pm.season.isin(DEV)].drop_duplicates(["season", "element", "fixture"])
    D = D.drop(columns=[c for c in ("total_points", "minutes") if c in D]).merge(
        pm.drop(columns="round"), on=["season", "element", "fixture"], how="left")
    H = pd.read_parquet(ROOT / "data" / "interim" / "hist_flags_transfers.parquet",
                        columns=["season", "round", "target_h", "element", "best", "now_cost", "selected_by_percent"])
    H = H[H.best & (H.target_h == T)].drop(columns=["best", "target_h"])
    agg = {f"pts_{v}": "sum" for v in V} | {"total_points": "sum", "minutes": "sum", "position": "first", "team_id": "first"}
    G = D.groupby(["season", "round", "element"], as_index=False).agg(agg)
    return G.merge(H, on=["season", "round", "element"], how="inner")


def pick(g, col):
    """FPL Bench squad: MILP over squad, starters, captain, vice and bench slots. Returns a dict of role -> index."""
    n = len(g)
    roles = ["start", "cap", "vice", "bgk", "b1", "b2", "b3"]
    k = len(roles)
    p = g[col].to_numpy(float)
    c = -np.concatenate([p * MULT[r] for r in roles])      # maximise
    pos = g.position.to_numpy()
    gk = (pos == "GKP").astype(float)
    A, lo, hi = [], [], []

    def add(row, l, h):
        A.append(row)
        lo.append(l)
        hi.append(h)
    z = np.zeros(n)
    R = {r: i for i, r in enumerate(roles)}

    def vec(parts):
        out = np.zeros(n * k)
        for r, w in parts.items():
            out[R[r] * n:(R[r] + 1) * n] = w
        return out
    squad_roles = ("start", "bgk", "b1", "b2", "b3")      # each squad player has exactly one of these
    for P_ in POS:
        m = (pos == P_).astype(float)
        add(vec({r: m for r in squad_roles}), SQUAD[P_], SQUAD[P_])
    add(vec({"start": np.ones(n)}), 11, 11)
    add(vec({"start": gk}), 1, 1)
    add(vec({"start": (pos == "DEF").astype(float)}), 3, 5)
    add(vec({"start": (pos == "FWD").astype(float)}), 1, 3)
    add(vec({"bgk": gk}), 1, 1)
    add(vec({"bgk": np.ones(n)}), 1, 1)
    for r in ("b1", "b2", "b3"):
        add(vec({r: 1 - gk}), 1, 1)
        add(vec({r: np.ones(n)}), 1, 1)
    add(vec({"cap": np.ones(n)}), 1, 1)
    add(vec({"vice": np.ones(n)}), 1, 1)
    cost = g.now_cost.to_numpy(float)
    add(vec({r: cost for r in squad_roles}), 0, 1000)
    for t in np.unique(g.team_id):
        m = (g.team_id.to_numpy() == t).astype(float)
        add(vec({r: m for r in squad_roles}), 0, 3)
    # per player: at most one squad role; captain and vice only for starters, not both
    rows = []
    for i in range(n):
        e = np.zeros(n)
        e[i] = 1
        add(vec({r: e for r in squad_roles}), 0, 1)
        add(vec({"cap": e, "vice": e, "start": -e}), -1, 0)
    res = milp(c, constraints=LinearConstraint(np.array(A), lo, hi), integrality=np.ones(n * k),
               bounds=Bounds(0, 1), options={"time_limit": 60})
    assert res.success, res.message
    x = res.x.reshape(k, n) > 0.5
    return {r: list(np.flatnonzero(x[R[r]])) for r in roles}


def score(g, sel):
    """Actual FPL points of the selection: automatic substitutions, then captain (vice if captain played 0)."""
    mins, pts, pos = g.minutes.to_numpy(), g.total_points.to_numpy(), g.position.to_numpy()
    xi = list(sel["start"])
    bench = [sel["bgk"][0]] + [sel[b][0] for b in ("b1", "b2", "b3")]
    # goalkeeper
    gk_xi = [i for i in xi if pos[i] == "GKP"][0]
    if mins[gk_xi] == 0 and mins[bench[0]] > 0:
        xi[xi.index(gk_xi)] = bench[0]
    for b in bench[1:]:
        out = [i for i in xi if mins[i] == 0 and pos[i] != "GKP"]
        if not out or mins[b] == 0:
            continue
        for o in out:                                       # first non-playing starter that b can legally replace
            trial = [b if i == o else i for i in xi]
            cnt = pd.Series(pos[trial]).value_counts()
            if cnt.get("DEF", 0) >= 3 and cnt.get("FWD", 0) >= 1 and cnt.get("MID", 0) >= 2:
                xi = trial
                break
    total = pts[xi].sum()
    cap, vice = sel["cap"][0], sel["vice"][0]
    if mins[cap] > 0:
        total += pts[cap]
    elif vice in xi and mins[vice] > 0:
        total += pts[vice]
    return float(total)


def main():
    G = load()
    lines = ["# Availability variants scored like FPL Bench (research, report only)\n",
             "Script: analysis/42_bench_flags.py. Variants from analysis/41_availability_flags.py (after team balance); "
             "xP given a start / substitute appearance from the full-xP backtest; development seasons, gameweeks with a "
             f"snapshot about {T} h before the deadline. 'known' uses the observed availability (a ceiling).\n"]
    own = G[G.selected_by_percent >= 1.0]
    per_gw = []
    for (s, r), g in own.groupby(["season", "round"]):
        row = {"season": s, "round": r, "n": len(g)}
        for v in V:
            e = g[f"pts_{v}"] - g.total_points
            row[f"rmse_{v}"], row[f"mae_{v}"] = float(np.sqrt((e ** 2).mean())), float(e.abs().mean())
        per_gw.append(row)
    M = pd.DataFrame(per_gw)
    t = M.groupby("season")[[f"rmse_{v}" for v in V]].mean()
    t.loc["all"] = M[[f"rmse_{v}" for v in V]].mean()
    lines += [f"RMSE, owned >= 1%, mean of per-gameweek values ({len(M)} gameweeks):\n", t.round(4).to_markdown(), ""]
    t = M.groupby("season")[[f"mae_{v}" for v in V]].mean()
    t.loc["all"] = M[[f"mae_{v}" for v in V]].mean()
    lines += ["MAE, owned >= 1%:\n", t.round(4).to_markdown(), ""]
    wins = {v: int((M[f"rmse_{v}"] < M["rmse_A"]).sum()) for v in ("A0", "B", "C")}
    lines += [f"Gameweeks with RMSE below A (live today): {wins} of {len(M)}.\n"]

    pts = []
    for (s, r), g in G.groupby(["season", "round"]):
        g = g[g.now_cost.notna() & g.team_id.notna()].reset_index(drop=True)
        row = {"season": s, "round": r}
        for v in V:
            row[v] = score(g, pick(g, f"pts_{v}"))
        pts.append(row)
        print(s, r, {v: row[v] for v in V}, flush=True)
    L = pd.DataFrame(pts)
    t = L.groupby("season")[V].sum().join(L.groupby("season").size().rename("gameweeks"))
    t.loc["all"] = list(L[V].sum()) + [len(L)]
    lines += ["Free Hit leaderboard: total actual points of the selected squads:\n", t.to_markdown(), ""]
    d = L[["C", "B"]].sub(L["A"], axis=0)
    lines += [f"Per gameweek vs A: C mean {d.C.mean():+.2f} (sd {d.C.std():.2f}, n {len(d)}), "
              f"B mean {d.B.mean():+.2f}; C ahead in {(d.C > 0).sum()}, level {(d.C == 0).sum()}, "
              f"behind {(d.C < 0).sum()}.\n"]
    (DOCS / "BENCH_FLAGS.md").write_text("\n".join(lines), encoding="utf-8")
    M.to_parquet(OUT / "bench_flags_metrics.parquet", index=False)
    L.to_parquet(OUT / "bench_flags_leaderboard.parquet", index=False)
    print("\n".join(lines))


if __name__ == "__main__":
    main()
