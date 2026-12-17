#!/usr/bin/env python3
"""Injured or dropped: flag history in the availability model, the pre-registered test (docs/DROPPED_PLAN.md).

Features from FPL's flags at earlier deadlines (data/interim/hist_flags_transfers.parquet) over the player's last 4
fixtures and his current run of zero-minute fixtures. Second stages on the first-stage availability model:
  H   first-stage log-odds + flag-history features (early run; no deadline snapshot), compared with A0;
  CH  variant C of 41 (deadline flags and transfers) + flag-history features (late runs), compared with C.
Walk-forward: second stage for season s fitted on 2020-21..s-1; development 2021-22..2025-26; 2026-27 reported.
All team-balanced as 41. Output: docs/DROPPED_RESULTS.md, data/analysis/dropped_predictions.parquet.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT, DOCS = ROOT / "data" / "analysis", ROOT / "docs"


def load_mod(name, rel):
    sp = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


M41 = load_mod("m41", "analysis/41_availability_flags.py")
B42 = load_mod("b42", "analysis/42_bench_flags.py")
AV, F26 = M41.AV, M41.F26
FIRST, DEV, REPORT, TARGETS = M41.FIRST_SNAP, M41.DEV, M41.REPORT, M41.TARGETS
HIST = ["fit_nostart4", "flag_nostart4", "unk_nostart4", "streak_flag_share", "streak_unknown", "regular_x_fit"]
VARS = {"H": M41.BASE + HIST, "C": M41.VARIANTS["C"], "CH": M41.VARIANTS["C"] + HIST}


def gw_flags():
    """Flag per (season, round, element) at that gameweek's deadline: 24 h snapshot, else 48 h; with the deadline."""
    H = pd.read_parquet(ROOT / "data" / "interim" / "hist_flags_transfers.parquet",
                        columns=["season", "round", "target_h", "element", "best", "status", "chance_of_playing_next_round"])
    H = H[H.best].sort_values("target_h").drop_duplicates(["season", "round", "element"])
    cop = H.chance_of_playing_next_round
    H["flag"] = (H.status.isin(["d", "i", "s", "n"]) | (cop.notna() & (cop < 100))).astype(float)
    return H[["season", "round", "element", "flag"]]


def history_features(master):
    """Features for every master row from 2020-21, from fixtures of earlier gameweeks only (plan A)."""
    F = gw_flags()
    dl = master.groupby(["season", "round"]).deadline.first()
    d = master[["season", "round", "element", "code", "fixture", "kickoff_time", "deadline", "minutes", "started",
                "st_n10"]].copy()
    d = d.merge(F, on=["season", "round", "element"], how="left")                     # flag at own gameweek g
    nxt = F.assign(round=F["round"] - 1).rename(columns={"flag": "flag_next"})       # flag at g+1, same season
    d = d.merge(nxt, on=["season", "round", "element"], how="left")
    d["dl_next"] = [dl.get((s, r + 1), pd.NaT) for s, r in zip(d.season, d["round"])]
    d = d.sort_values(["code", "deadline", "kickoff_time"]).reset_index(drop=True)
    out = {c: np.full(len(d), np.nan) for c in HIST}
    for _, idx in d.groupby("code").indices.items():
        g = d.iloc[idx]
        dls = g.deadline.to_numpy()
        mins = g.minutes.to_numpy()
        started = g.started.to_numpy()
        f0, f1, dn = g.flag.to_numpy(), g.flag_next.to_numpy(), g.dl_next.to_numpy()
        cur = (g.season >= FIRST).to_numpy()
        # flag of row j using g only (base) and using g or g+1 (full; valid when g+1's deadline has passed)
        kb, fb = ~np.isnan(f0), np.nan_to_num(f0)
        kf = kb | ~np.isnan(f1)
        ff = np.maximum(fb, np.nan_to_num(f1))
        ckf, cff = np.concatenate([[0], np.cumsum(kf)]), np.concatenate([[0], np.cumsum(ff * kf)])
        played = np.flatnonzero(mins > 0)
        for k in np.flatnonzero(cur):
            p = np.searchsorted(dls, dls[k], side="left")              # rows of earlier gameweeks: 0..p-1

            def flag_of(j):
                if not pd.isna(dn[j]) and dn[j] < dls[k]:
                    return ff[j] if kf[j] else np.nan
                return fb[j] if kb[j] else np.nan
            fit = fl = unk = 0
            for j in range(max(0, p - 4), p):
                if started[j] == 1:
                    continue
                fj = flag_of(j)
                if np.isnan(fj):
                    unk += 1
                elif fj == 1:
                    fl += 1
                else:
                    fit += 1
            q = np.searchsorted(played, p, side="left")
            s = played[q - 1] + 1 if q > 0 else 0                       # current zero-minute run: rows s..p-1
            n_st = p - s
            n_kn, n_fl = ckf[p] - ckf[s], cff[p] - cff[s]
            j = p - 1
            while j >= s and not (not pd.isna(dn[j]) and dn[j] < dls[k]):   # rows whose g+1 is not yet past
                n_kn += (1 if kb[j] else 0) - (1 if kf[j] else 0)
                n_fl += (fb[j] if kb[j] else 0) - (ff[j] if kf[j] else 0)
                j -= 1
            gi = idx[k]
            out["fit_nostart4"][gi], out["flag_nostart4"][gi], out["unk_nostart4"][gi] = fit, fl, unk
            out["streak_flag_share"][gi] = n_fl / n_kn if n_kn else 0.0
            out["streak_unknown"][gi] = float(n_st > 0 and n_kn == 0)
            out["regular_x_fit"][gi] = fit * (np.nan_to_num(g.st_n10.iloc[k]) / 10)
    for c in HIST:
        d[c] = out[c]
    return d[d.season >= FIRST][["season", "element", "fixture"] + HIST]


def fit_walk(D, cols, tag):
    for c in ("none", "start", "sub"):
        D[f"{tag}_{c}"] = np.nan
    for ts in DEV + REPORT:
        tr, te = D[D.season < ts], D[D.season == ts]
        m = M41.make_model().fit(tr[cols].to_numpy(float), tr.cls.to_numpy())
        assert list(m.classes_) == [0, 1, 2]
        D.loc[te.index, [f"{tag}_none", f"{tag}_start", f"{tag}_sub"]] = m.predict_proba(te[cols].to_numpy(float))
    return D


def balance_all(D, master, tags, by):
    for v in tags:
        for c in ("none", "start", "sub"):
            D[f"{v}b_{c}"] = np.nan
    for key, g in D[D.season.isin(DEV + REPORT)].groupby(by):
        ts = key[0] if isinstance(key, tuple) else key
        n_sub = M41.n_sub_target(master, ts, int(round(g.five_subs.mean())))
        for v in tags:
            D.loc[g.index, [f"{v}b_none", f"{v}b_start", f"{v}b_sub"]] = M41.balanced(g, [f"{v}_none", f"{v}_start", f"{v}_sub"], n_sub)
    return D


def late_rows(master, P):
    """The rows and features of 41 (gameweeks with a 24 h / 48 h snapshot, players in it)."""
    H = pd.read_parquet(ROOT / "data" / "interim" / "hist_flags_transfers.parquet")
    S = M41.snapshot_features(H[H.season >= FIRST])
    D = pd.concat([P.merge(S[S.target_h == T], on=["season", "round", "element"], how="inner") for T in TARGETS],
                  ignore_index=True)
    D["kickoff_time"] = pd.to_datetime(D.kickoff_time)
    D["ret_after"] = [M41.return_after(n, t, k) for n, t, k in zip(D.news, D.snapshot_utc, D.kickoff_time)]
    return D


def logodds(D):
    eps = 1e-6
    D["lo_start"] = np.log(D.p_start.clip(eps) / D.p_none.clip(eps))
    D["lo_sub"] = np.log(D.p_sub.clip(eps) / D.p_none.clip(eps))
    D["A0_none"], D["A0_start"], D["A0_sub"] = D.p_none, D.p_start, D.p_sub
    return D


def ll(E, v):
    return M41.ll_rows(E[[f"{v}b_none", f"{v}b_start", f"{v}b_sub"]].to_numpy(float), E.cls.to_numpy())


def check(E, new, old, by_target):
    """Rule D for `new` against `old`: every development season (and target), calibration, target group."""
    dev = E[E.season.isin(DEV)]
    keys = ["target_h", "season"] if by_target else ["season"]
    t = dev.groupby(keys)[[f"ll_{new}", f"ll_{old}"]].mean()
    beats = bool((t[f"ll_{new}"] < t[f"ll_{old}"]).all())
    y = dev.cls.to_numpy()
    cal = {k: AV.calib((y == i).astype(float), dev[f"{new}b_{k}"].to_numpy(float)) for k, i in (("start", 1), ("sub", 2))}
    cal_ok = all(abs(a - b) <= 0.01 and 0.9 <= s <= 1.1 for a, b, s in cal.values())
    tg = dev[dev.target_group]
    grp = tg[f"ll_{new}"].mean() < tg[f"ll_{old}"].mean() if not by_target else tg[f"ll_{new}"].mean() <= tg[f"ll_{old}"].mean()
    return {"beats": beats, "cal_ok": cal_ok, "group": bool(grp), "cal": cal, "table": t,
            "pass": beats and cal_ok and bool(grp), "group_ll": (tg[f"ll_{new}"].mean(), tg[f"ll_{old}"].mean(), len(tg))}


def bench(E):
    """FPL Bench-style scoring of C against CH at 24 h (as 42_bench_flags.py)."""
    E = E[E.season.isin(DEV) & (E.target_h == 24)]
    X = pd.concat([pd.read_parquet(OUT / "full_xp" / f"full_xp_{s}.parquet") for s in DEV], ignore_index=True)
    E = E.merge(X[["season", "element", "fixture", "xp_start", "xp_sub"]], on=["season", "element", "fixture"], how="left")
    E[["xp_start", "xp_sub"]] = E[["xp_start", "xp_sub"]].fillna(0.0)
    for v in ("C", "CH"):
        E[f"pts_{v}"] = E[f"{v}b_start"] * E.xp_start + E[f"{v}b_sub"] * E.xp_sub
    pm = pd.read_csv(ROOT / "data" / "fpl" / "fpl_player_match.csv",
                     usecols=["season", "element", "fixture", "total_points", "minutes", "team_id"])
    pm = pm[pm.season.isin(DEV)].drop_duplicates(["season", "element", "fixture"])
    E = E.drop(columns=[c for c in ("minutes", "total_points") if c in E]).merge(pm, on=["season", "element", "fixture"], how="left")
    H = pd.read_parquet(ROOT / "data" / "interim" / "hist_flags_transfers.parquet",
                        columns=["season", "round", "target_h", "element", "best", "now_cost", "selected_by_percent"])
    H = H[H.best & (H.target_h == 24)].drop(columns=["best", "target_h"])
    G = (E.groupby(["season", "round", "element"], as_index=False)
         .agg(pts_C=("pts_C", "sum"), pts_CH=("pts_CH", "sum"), total_points=("total_points", "sum"),
              minutes=("minutes", "sum"), position=("position", "first"), team_id=("team_id", "first"))
         .merge(H, on=["season", "round", "element"], how="inner"))
    own = G[G.selected_by_percent >= 1.0]
    r = own.groupby(["season", "round"]).apply(lambda g: pd.Series(
        {v: np.sqrt(((g[f"pts_{v}"] - g.total_points) ** 2).mean()) for v in ("C", "CH")}))
    pts = []
    for (s, rd), g in G.groupby(["season", "round"]):
        g = g[g.now_cost.notna() & g.team_id.notna()].reset_index(drop=True)
        pts.append({v: B42.score(g, B42.pick(g, f"pts_{v}")) for v in ("C", "CH")})
    L = pd.DataFrame(pts)
    return r.mean(), L.sum(), len(L), (L.CH - L.C)


def main():
    master = pd.read_parquet(OUT / "master.parquet")
    master = master[master.position.isin(AV.POS)].reset_index(drop=True)
    hist = history_features(master)
    hist.to_parquet(OUT / "dropped_features.parquet", index=False)
    P = M41.first_stage(master).merge(hist, on=["season", "element", "fixture"], how="left")
    assert P[HIST].notna().all().all(), "history features missing"
    P["target_group"] = (P.st_n10.fillna(0) >= 7) & ((P.fit_nostart4 + P.flag_nostart4 + P.unk_nostart4) >= 1)

    # early run: H against A0, every player-fixture
    Dh = logodds(P.copy().reset_index(drop=True))
    Dh = fit_walk(Dh, VARS["H"], "H")
    Dh = balance_all(Dh, master, ["A0", "H"], ["season"])
    Eh = Dh[Dh.season.isin(DEV + REPORT)].copy()
    for v in ("A0", "H"):
        Eh[f"ll_{v}"] = ll(Eh, v)
    rh = check(Eh, "H", "A0", by_target=False)
    print("H", rh["pass"], flush=True)

    # late runs: CH against C
    Dl = logodds(late_rows(master, P))
    Dl = fit_walk(Dl, VARS["C"], "C")
    Dl = fit_walk(Dl, VARS["CH"], "CH")
    Dl = balance_all(Dl, master, ["C", "CH"], ["season", "target_h"])
    El = Dl[Dl.season.isin(DEV + REPORT)].copy()
    for v in ("C", "CH"):
        El[f"ll_{v}"] = ll(El, v)
    rc = check(El, "CH", "C", by_target=True)
    print("CH", rc["pass"], flush=True)
    keep = ["season", "round", "element", "fixture", "cls", "target_group"] + HIST
    pd.concat([Eh[keep + ["A0b_start", "Hb_start", "ll_A0", "ll_H"]].assign(target_h=0),
               El[keep + ["target_h", "Cb_start", "CHb_start", "ll_C", "ll_CH"]]], ignore_index=True
              ).to_parquet(OUT / "dropped_predictions.parquet", index=False)
    report(Eh, El, rh, rc)


def report(Eh, El, rh, rc):
    L = ["# Injured or dropped: results\n",
         "Plan (written before any run): docs/DROPPED_PLAN.md. Script: analysis/44_injured_vs_dropped.py.\n",
         f"**H (early run): {'ADOPTED' if rh['pass'] else 'NOT ADOPTED'}** (below A0 in every development season: "
         f"{rh['beats']}; calibrated: {rh['cal_ok']}; target group better: {rh['group']}).\n",
         f"**CH (late runs): {'REPLACES C' if rc['pass'] else 'DOES NOT REPLACE C'}** (below C in every development "
         f"season and target: {rc['beats']}; calibrated: {rc['cal_ok']}; target group not worse: {rc['group']}).\n"]
    t = Eh.groupby("season")[["ll_A0", "ll_H"]].mean().join(Eh.groupby("season").size().rename("rows"))
    L += ["Early run, log loss after balance:\n", t.round(4).to_markdown(), ""]
    t = El.groupby(["target_h", "season"])[["ll_C", "ll_CH"]].mean().join(El.groupby(["target_h", "season"]).size().rename("rows"))
    L += ["Late runs, log loss after balance:\n", t.round(4).reset_index().to_markdown(index=False), ""]
    g1, g2 = rh["group_ll"], rc["group_ll"]
    L += [f"Target group (7+ starts in last 10, a non-start in last 4), development: H {g1[0]:.4f} vs A0 {g1[1]:.4f} "
          f"({g1[2]:,} rows); CH {g2[0]:.4f} vs C {g2[1]:.4f} ({g2[2]:,} rows).\n"]
    cal = pd.DataFrame({f"{n} {k}": r["cal"][k] for n, r in (("H", rh), ("CH", rc)) for k in ("start", "sub")},
                       index=["mean predicted", "observed", "slope"]).T
    L += ["Calibration, pooled development after balance:\n", cal.round(4).to_markdown(), ""]
    dev = Eh[Eh.season.isin(DEV)]
    for lab, sub in (("all rows", dev), ("target group", dev[dev.target_group])):
        b = pd.cut(sub.fit_nostart4, [-1, 0, 1, 2, 4], labels=["0", "1", "2", "3-4"])
        t = sub.groupby(b).agg(rows=("cls", "size"), observed=("cls", lambda s: (s == 1).mean()),
                               A0=("A0b_start", "mean"), H=("Hb_start", "mean"), ll_A0=("ll_A0", "mean"), ll_H=("ll_H", "mean"))
        L += [f"Early run, P(start) by fixtures not started while fit in the last 4 ({lab}, development):\n",
              t.round(3).to_markdown(), ""]
    dl = El[El.season.isin(DEV) & (El.target_h == 24)]
    b = pd.cut(dl.fit_nostart4, [-1, 0, 1, 2, 4], labels=["0", "1", "2", "3-4"])
    t = dl.groupby(b).agg(rows=("cls", "size"), observed=("cls", lambda s: (s == 1).mean()),
                          C=("Cb_start", "mean"), CH=("CHb_start", "mean"), ll_C=("ll_C", "mean"), ll_CH=("ll_CH", "mean"))
    L += ["Late run (24 h), P(start) by fixtures not started while fit in the last 4 (development):\n", t.round(3).to_markdown(), ""]
    unk = (Eh.unk_nostart4 > 0).groupby(Eh.season).mean()
    L += ["Coverage: share of rows with an unknown flag among non-starts in the last 4:\n", unk.round(3).to_frame("share").to_markdown(), ""]
    rm, pts, n, d = bench(El)
    L += [f"FPL Bench-style, 24 h, development ({n} gameweeks): RMSE owned >= 1% C {rm['C']:.4f}, CH {rm['CH']:.4f}; "
          f"Free Hit points C {pts['C']:.0f}, CH {pts['CH']:.0f} (CH - C per gameweek mean {d.mean():+.2f}, sd {d.std():.2f}).\n"]
    # 2026-27, GW15 regulars with at most one start in the last four (the Semenyo example)
    ids = pd.read_csv(ROOT / "data" / "fpl" / "fpl_player_ids.csv", usecols=["season", "element", "web_name"])
    r = Eh[(Eh.season == REPORT[0]) & (Eh["round"] == 15)].merge(ids, on=["season", "element"], how="left")
    r = r[(r.A0b_start > 0.6) & (r.fit_nostart4 + r.flag_nostart4 + r.unk_nostart4 >= 3)]
    L += ["2026-27 GW15, early run: players with P(start) > 0.6 (A0) and 3+ non-starts in the last 4:\n",
          r[["web_name", "fit_nostart4", "flag_nostart4", "unk_nostart4", "A0b_start", "Hb_start", "cls"]]
          .rename(columns={"cls": "outcome (1 start, 2 sub, 0 none)"}).round(3).to_markdown(index=False), ""]
    (DOCS / "DROPPED_RESULTS.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
