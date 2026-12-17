#!/usr/bin/env python3
"""Flags and transfers in the availability model: the pre-registered test (docs/AVAILABILITY_FLAGS_PLAN.md).

Second stage on top of the availability model (30_availability.py): a multinomial logistic regression of the
outcome (none / start / sub) on the first stage's out-of-sample log-odds and features of an FPL snapshot taken
about 24 h or 48 h before the deadline (data/interim/hist_flags_transfers.parquet, pipeline/13).
Variants: A0 first stage; A first stage + apply_flags (live today); B second stage with flag features; C B + transfer
features. All are then team-balanced as live (26_forecast.balance). Walk-forward: the second stage for test season s
is fitted on snapshot rows of 2020-21..s-1. Development 2021-22..2025-26; 2026-27 reported only.
First-stage predictions: data/analysis/availability_predictions.parquet (fold models) for 2020-21..2025-26; for
2026-27 the live model data/models/availability_live_2026-27.pkl (fitted on the same seasons as that fold).
Output: docs/AVAILABILITY_FLAGS_RESULTS.md, data/analysis/availability_flags_predictions.parquet. Read-only otherwise.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parent.parent
OUT, DOCS = ROOT / "data" / "analysis", ROOT / "docs"
FIRST_SNAP = "2020-21"
DEV = ["2021-22", "2022-23", "2023-24", "2024-25", "2025-26"]
REPORT = ["2026-27"]
TARGETS = (24, 48)


def load_mod(name, rel):
    sp = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


AV = load_mod("av", "analysis/30_availability.py")
F26 = load_mod("f26", "analysis/26_forecast.py")

FLAG = (["st_d", "st_i", "st_s", "st_n", "st_u", "cop_0", "cop_25", "cop_50", "cop_75", "ret_after", "news_age"])
TRANSFER = ["sell", "buy", "net", "log_h", "log_h_x_sell", "log_h_x_net"]
BASE = ["lo_start", "lo_sub"]
VARIANTS = {"B": BASE + FLAG, "C": BASE + FLAG + TRANSFER}


def return_after(news, snap_t, kickoff):
    """1 if the news gives a return date after the kickoff (the rule of apply_flags)."""
    m = F26.RETURN.search(news or "")
    if not m:
        return 0.0
    back = pd.Timestamp(f"{m.group(1)} {m.group(2)} {snap_t.year}")
    if back < snap_t - pd.Timedelta(days=60):
        back = pd.Timestamp(f"{m.group(1)} {m.group(2)} {snap_t.year + 1}")
    return float(kickoff < back)


def snapshot_features(H):
    """Per (season, round, target_h, element) features of the best snapshot (plan A)."""
    H = H.copy()
    # total managers: the snapshot's own, else the nearest (in time) snapshot of the same season that has it
    tp = H.dropna(subset=["total_players"]).drop_duplicates(["season", "snapshot_utc"])[["season", "snapshot_utc", "total_players"]]
    miss = H.total_players.isna()
    if miss.any():
        fill = {}
        for (s, t) in H.loc[miss, ["season", "snapshot_utc"]].drop_duplicates().itertuples(index=False):
            c = tp[tp.season == s]
            fill[(s, t)] = float(c.total_players.iloc[(c.snapshot_utc - t).abs().argmin()]) if len(c) else np.nan
        H.loc[miss, "total_players"] = [fill[(s, t)] for s, t in zip(H.season[miss], H.snapshot_utc[miss])]
    H = H[H.best].copy()
    st = H.status.fillna("a")
    for s in "disnu":
        H[f"st_{s}"] = (st == s).astype(float)
    cop = H.chance_of_playing_next_round
    for c in (0, 25, 50, 75):
        H[f"cop_{c}"] = (cop == c).astype(float)
    flagged = (st != "a") | (cop.fillna(100) < 100)
    added = pd.to_datetime(H.news_added, utc=True, errors="coerce").dt.tz_convert(None)
    age = ((H.snapshot_utc - added).dt.total_seconds() / 86400).clip(lower=0)
    H["news_age"] = np.where(flagged, np.log1p(age.fillna(0)), 0.0)
    H["flagged"] = flagged.astype(int)
    owners = H.selected_by_percent.fillna(0) / 100 * H.total_players
    tin, tout = H.transfers_in_event.fillna(0), H.transfers_out_event.fillna(0)
    tot = tin.groupby([H.season, H["round"], H.target_h]).transform("sum").clip(lower=1)
    H["sell"] = tout / (owners + 1000)
    H["buy"] = (tin / (owners + 1000)).clip(upper=50)
    net = (tin - tout) / tot * 100
    H["net"] = np.sign(net) * np.log1p(net.abs())
    H["log_h"] = np.log(H.hours_before.clip(lower=1))
    H["log_h_x_sell"], H["log_h_x_net"] = H.log_h * H.sell, H.log_h * H.net
    keep = ["season", "round", "target_h", "element", "snapshot_utc", "hours_before", "status", "chance_of_playing_next_round",
            "news", "flagged"] + FLAG[:-2] + ["news_age"] + TRANSFER
    return H[[c for c in keep if c in H]]


def first_stage(master):
    P = pd.read_parquet(OUT / "availability_predictions.parquet")
    P = P[P.season.isin([FIRST_SNAP] + DEV)][["season", "round", "element", "fixture", "was_home", "position", "cls",
                                               "p_none", "p_start", "p_sub"]]
    live = AV.load_live(REPORT[0])
    m = master[master.season == REPORT[0]].reset_index(drop=True)
    Q = AV.predict(live["model"], m)
    L = m[["season", "round", "element", "fixture", "was_home", "position"]].assign(
        cls=AV.classes(m), p_none=Q[:, 0], p_start=Q[:, 1], p_sub=Q[:, 2])
    P = pd.concat([P, L], ignore_index=True)
    k = master[["season", "element", "fixture", "kickoff_time", "st_n10", "five_subs"]]
    return P.merge(k, on=["season", "element", "fixture"], how="left")


def n_sub_target(master, season, five):
    """Mean substitute appearances per team-match in earlier seasons of the same substitution regime (the
    2026-12-13 amendment's target for five-sub seasons; clarified before the run for the three-sub seasons)."""
    m = master[(master.season < season) & (master.five_subs == five)]
    sub_app = (m.started == 0) & (m.minutes > 0)
    return float(sub_app.groupby([m.season, m.fixture, m.was_home]).sum().mean())


def make_model():
    return Pipeline([("z", StandardScaler()), ("lr", LogisticRegression(C=1.0, max_iter=5000))])


def ll_rows(P, y):
    return -np.log(np.clip(P[np.arange(len(y)), y], 1e-12, 1))


def balanced(df, cols, n_sub):
    """Team balance of the next gameweek (26_forecast.balance) applied per (round): returns (none, start, sub)."""
    out = df[["round", "fixture", "was_home"]].copy()
    out["p_none"], out["p_start"], out["p_sub"] = (df[c].to_numpy() for c in cols)
    res = []
    for r, g in out.groupby("round"):
        res.append(F26.balance(g, r, n_sub))
    b = pd.concat(res).loc[df.index]
    return b[["p_none", "p_start", "p_sub"]].to_numpy()


def main():
    master = pd.read_parquet(OUT / "master.parquet")
    master = master[master.position.isin(AV.POS)].reset_index(drop=True)
    H = pd.read_parquet(ROOT / "data" / "interim" / "hist_flags_transfers.parquet")
    S = snapshot_features(H[H.season >= FIRST_SNAP])
    P = first_stage(master)
    rows = []
    for T in TARGETS:
        s = S[S.target_h == T]
        d = P.merge(s, on=["season", "round", "element"], how="inner")      # gameweeks with a snapshot; players in it
        rows.append(d)
    D = pd.concat(rows, ignore_index=True)
    D["kickoff_time"] = pd.to_datetime(D.kickoff_time)
    D["ret_after"] = [return_after(n, t, k) for n, t, k in zip(D.news, D.snapshot_utc, D.kickoff_time)]
    eps = 1e-6
    D["lo_start"] = np.log(D.p_start.clip(eps) / D.p_none.clip(eps))
    D["lo_sub"] = np.log(D.p_sub.clip(eps) / D.p_none.clip(eps))
    y_all = D.cls.to_numpy()

    # A: apply_flags with the snapshot (next gameweek only, return date as in the live rule)
    k = np.ones(len(D))
    out_flag = D.status.isin(["i", "s", "n"]).to_numpy()
    cop = D.chance_of_playing_next_round.to_numpy(float)
    k = np.where(~np.isnan(cop), np.minimum(k, cop / 100), k)
    has_ret = D.news.fillna("").str.contains(F26.RETURN).to_numpy()
    k = np.where(out_flag & ~has_ret, 0.0, k)
    k = np.where(D.ret_after.to_numpy() == 1, 0.0, k)
    D["A_start"], D["A_sub"] = D.p_start * k, D.p_sub * k
    D["A_none"] = 1 - D.A_start - D.A_sub
    D["A0_none"], D["A0_start"], D["A0_sub"] = D.p_none, D.p_start, D.p_sub

    # B, C: second stage, walk-forward
    for v, cols in VARIANTS.items():
        for c in ("none", "start", "sub"):
            D[f"{v}_{c}"] = np.nan
        for ts in DEV + REPORT:
            tr, te = D[(D.season < ts)], D[D.season == ts]
            m = make_model().fit(tr[cols].to_numpy(float), tr.cls.to_numpy())
            assert list(m.classes_) == [0, 1, 2]
            Q = m.predict_proba(te[cols].to_numpy(float))
            D.loc[te.index, [f"{v}_none", f"{v}_start", f"{v}_sub"]] = Q
            print(v, ts, "fitted on", len(tr), "rows", flush=True)

    # balance: each (season, target), per round, team-matches of the next gameweek
    V = ["A0", "A", "B", "C"]
    for v in V:
        for c in ("none", "start", "sub"):
            D[f"{v}b_{c}"] = np.nan
    for (ts, T), g in D[D.season.isin(DEV + REPORT)].groupby(["season", "target_h"]):
        five = int(round(g.five_subs.mean()))
        n_sub = n_sub_target(master, ts, five)
        for v in V:
            D.loc[g.index, [f"{v}b_none", f"{v}b_start", f"{v}b_sub"]] = balanced(
                g, [f"{v}_none", f"{v}_start", f"{v}_sub"], n_sub)
        print("balanced", ts, T, "n_sub", round(n_sub, 3), flush=True)

    E = D[D.season.isin(DEV + REPORT)].copy()
    y = E.cls.to_numpy()
    for v in V:
        for tag in ("", "b"):
            E[f"ll_{v}{tag}"] = ll_rows(E[[f"{v}{tag}_none", f"{v}{tag}_start", f"{v}{tag}_sub"]].to_numpy(float), y)
    E.drop(columns=["news"]).to_parquet(OUT / "availability_flags_predictions.parquet", index=False)
    report(E, V)


def calib_v(E, v):
    y = E.cls.to_numpy()
    return {k: AV.calib((y == i).astype(float), E[f"{v}b_{k}"].to_numpy(float)) for k, i in (("start", 1), ("sub", 2))}


def report(E, V):
    lines = ["# Flags and transfers in the availability model: results\n",
             "Plan (written before any run): docs/AVAILABILITY_FLAGS_PLAN.md. Script: analysis/41_availability_flags.py. "
             "Data: pipeline/13_build_hist_flags.py.\n",
             "Clarification made before the run: for the three-substitute seasons (2021-22) the team balance targets the "
             "mean substitute appearances of earlier three-substitute seasons; five-substitute seasons use the "
             "2026-12-13 amendment's target. Players missing from the snapshot are left out of the rows.\n"]
    tab = (E.groupby(["target_h", "season"])[[f"ll_{v}b" for v in V] + [f"ll_{v}" for v in V]]
           .mean().join(E.groupby(["target_h", "season"]).size().rename("rows")))
    dev = E[E.season.isin(DEV)]
    verdict = {}
    for v in ("B", "C"):
        beats = all((tab.loc[(T, s), f"ll_{v}b"] < tab.loc[(T, s), "ll_Ab"]) for T in TARGETS for s in DEV)
        cal = calib_v(dev, v)
        cal_ok = all(abs(a - b) <= 0.01 and 0.9 <= sl <= 1.1 for a, b, sl in cal.values())
        fl = dev[dev.flagged == 1]
        flag_ok = fl[f"ll_{v}b"].mean() <= fl["ll_Ab"].mean()
        verdict[v] = {"beats A every season and target": beats, "calibrated": cal_ok,
                      "flagged not worse": bool(flag_ok), "pass": beats and cal_ok and bool(flag_ok), "cal": cal}
    c_over_b = all((tab.loc[(T, s), "ll_Cb"] < tab.loc[(T, s), "ll_Bb"]) for T in TARGETS for s in DEV)
    if verdict["C"]["pass"] and verdict["B"]["pass"] and c_over_b:
        decision = "C adopted (flags + transfers)"
    elif verdict["B"]["pass"]:
        decision = "B adopted (flags only)" + ("; C not adopted: it does not beat B in every season and target" if verdict["C"]["pass"] else "")
    elif verdict["C"]["pass"]:
        decision = "C passes but B does not; the rule adopts C only together with B: neither adopted, apply_flags stays"
    else:
        decision = "neither adopted; apply_flags stays"
    lines += [f"**Rule: {decision}.**\n"]
    for v in ("B", "C"):
        x = verdict[v]
        lines += [f"- {v}: beats A in every development season at 24 h and 48 h: {x['beats A every season and target']}; "
                  f"calibrated: {x['calibrated']}; flagged players not worse than A: {x['flagged not worse']}."]
    lines += [f"- C below B in every development season and target: {c_over_b}.", "",
              "Log loss after team balance (b) and before, by target and season:\n",
              tab.round(4).reset_index().to_markdown(index=False), ""]
    pooled = dev.groupby("target_h")[[f"ll_{v}b" for v in V]].mean()
    lines += ["Pooled development log loss after balance:\n", pooled.round(4).to_markdown(), ""]
    cal = pd.DataFrame({f"{v} {k}": verdict[v]["cal"][k] for v in ("B", "C") for k in ("start", "sub")},
                       index=["mean predicted", "observed", "slope"]).T
    for k, i in (("start", 1), ("sub", 2)):
        for v in ("A0", "A"):
            cal.loc[f"{v} {k}"] = AV.calib((dev.cls.to_numpy() == i).astype(float), dev[f"{v}b_{k}"].to_numpy(float))
    lines += ["Calibration, pooled development rows after balance:\n", cal.round(4).to_markdown(), ""]
    # groups
    g = dev.assign(group=np.where(dev.st_n10 >= 7, "regular (7+ of 10)", "other"))
    g["flag"] = np.where(g.status.isin(["i", "s", "n", "u"]), "out (" + g.status + ")",
                         np.where(g.chance_of_playing_next_round.notna() & (g.chance_of_playing_next_round < 100),
                                  "chance " + g.chance_of_playing_next_round.fillna(0).astype(int).astype(str),
                                  np.where(g.status == "d", "d", "none")))
    g["sell_bin"] = pd.cut(g.sell, [-1, 0.01, 0.05, 0.2, 100], labels=["<1%", "1-5%", "5-20%", ">20%"])
    for col in ("group", "flag", "sell_bin"):
        t = g.groupby(col)[[f"ll_{v}b" for v in V]].mean().join(g.groupby(col).size().rename("rows"))
        lines += [f"Development, by {col} (log loss after balance, both targets):\n", t.round(4).to_markdown(), ""]
    for col, lab in (("flag", "P(start) by flag"),):
        t = g.groupby(col).agg(rows=("cls", "size"), observed=("cls", lambda s: (s == 1).mean()),
                               **{v: (f"{v}b_start", "mean") for v in V})
        lines += [f"Development, {lab}: observed start rate and mean predicted after balance:\n", t.round(3).to_markdown(), ""]
    hb = pd.cut(dev.hours_before, [0, 18, 30, 42, 54, 72])
    t = dev.groupby(hb)[[f"ll_{v}b" for v in V]].mean().join(dev.groupby(hb).size().rename("rows"))
    lines += ["Development, by hours before the deadline:\n", t.round(4).to_markdown(), ""]
    for v in ("A", "B", "C"):
        q = pd.qcut(dev[f"{v}b_start"].rank(method="first"), 10, labels=False)
        rel = dev.groupby(q).agg(pred=(f"{v}b_start", "mean"), obs=("cls", lambda s: (s == 1).mean()))
        lines += [f"Reliability of P(start), {v}, by decile (development):\n", rel.round(3).T.to_markdown(), ""]
    rep = E[E.season.isin(REPORT)]
    if len(rep):
        t = rep.groupby("target_h")[[f"ll_{v}b" for v in V]].mean().join(rep.groupby("target_h").size().rename("rows"))
        lines += [f"Reported only, {REPORT[0]} (gameweeks with a snapshot):\n", t.round(4).to_markdown(), ""]
    (DOCS / "AVAILABILITY_FLAGS_RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
