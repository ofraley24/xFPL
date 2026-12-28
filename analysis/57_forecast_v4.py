#!/usr/bin/env python3
"""Model v4: v3 with a new availability model for the NEXT gameweek. Writes only to data/forecasts_v4; from gameweek 20 of 2026-27
pipeline/publish_v4.py copies its forecasts to the live folder (docs/MODEL_V4.md).

    python analysis/57_forecast_v4.py [--dry-run] [--snapshot X] [--version last|24] [--no-own-odds]

52_forecast_v3.py runs unchanged with its gates (odds, points model, later gameweeks); its P(start) and P(sub) for the next gameweek are then
replaced by v4's (docs/MODEL_V4_PLAN.md): flags, transfers and injury history (56_squad_v4.py), the squad network, and one goalkeeper plus
ten outfield starts per team. version `last` is the frozen design, for a snapshot 90 minutes to 12 hours before the deadline; `24` is the
variant for day-old information. Without --version the snapshot's age decides. A failed gate writes nothing.
"""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pipeline"))


def load_mod(name, path):
    sp = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


F52 = load_mod("f52", "analysis/52_forecast_v3.py")
S = load_mod("s56", "analysis/56_squad_v4.py")
F49, F26, SQ, KEY, SEASON = F52.F49, F52.F26, F52.SQ, F52.KEY, F52.SEASON
F49.FORECASTS = F26.FORECASTS = ROOT / "data" / "forecasts_v4"
H1 = pd.Timedelta(hours=1)


def departed(d, boot, fixtures, t):
    """Rows of players who left the game ('u'): the forecast drops them, but the training data's team ranks and sums include them."""
    el = pd.DataFrame(boot["elements"])
    el = el[(el.status == "u") & el.element_type.isin(F26.POS) & ~el.id.isin(d.element)]
    r = [dict(season=SEASON, fixture=x["id"], element=e.id, round=t, code=e.code, was_home=x["team_h"] == e.team, position=F26.POS[e.element_type], kickoff_time=x["kickoff_time"])
         for x in fixtures if x["event"] == t and not x["finished"] for e in el[el.team.isin([x["team_h"], x["team_a"]])].itertuples()]
    return pd.DataFrame(r, columns=KEY + ["round", "code", "was_home", "position", "kickoff_time"])


def main(args):
    version = args[args.index("--version") + 1] if "--version" in args else None
    args = [a for i, a in enumerate(args) if a != "--version" and (i == 0 or args[i - 1] != "--version")]
    gates, seen, note = [], {}, {}

    def gate(name, ok, detail=""):
        gates.append((name, bool(ok), detail))
        print(("PASS " if ok else "FAIL ") + name + ("  " + detail if detail else ""), flush=True)
        if not ok:
            sys.exit("V4 GATE FAILED: nothing written")

    # what v3's run already works out, kept for reuse
    squad0, design0, features0, assemble0, run0, write0 = F52.live_squad, F52.design, SQ.features, SQ.assemble, F49.forecast, F26.write

    def live_squad(d, boot, fixtures, deadline):
        seen.update(boot=boot, fixtures=fixtures, deadline=deadline)
        return squad0(d, boot, fixtures, deadline)

    def design(X2, sq, fl):
        seen["X2"] = X2.reset_index(drop=True)
        return design0(X2, sq, fl)

    def features(x, apps, games, values, players):
        seen.update(x=x, games=games, players=players)
        return features0(x, apps, games, values, players)

    def assemble(*a, **k):
        seen["app"], cg = assemble0(*a, **k)
        return seen["app"], cg

    def network(v, k_of):
        """Start and substitute probabilities of the squad network for the matches in seen['x'] (players and clubs of this deadline)."""
        x, g = seen["x"], seen["games"]
        fall = dict(zip(x.player_id, x.position.map(S.FALLBACK)))
        q, l, fall = S.season_history(pd.Timestamp(f"{SEASON[:4]}-07-01"), seen["app"], g[g.game_id < 0], seen["players"], fall)
        tg = x.drop_duplicates(["fixture", "club"])
        tg = pd.DataFrame({"game_id": -tg.fixture, "club": tg.club, "cut": np.minimum(S.day(tg.deadline), S.day(tg.kickoff_time))})
        I = S.inputs_for(q, l, tg, fall)
        note["teams_in_network"], note["teams"] = len(I), len(tg)
        p = S.run_net(S.load_npz(f"net_{v}"), I, k_of).rename(columns={"q_s": f"q{v.lower()}_s", "q_u": f"q{v.lower()}_u"})
        return p.assign(fixture=-p.game_id).drop(columns=["q_n", "game_id"])

    def apply_v4(o, el, snap_t, t):
        """o: v3's result, with its own flags already applied."""
        boot, fixtures, deadline = seen["boot"], seen["fixtures"], seen["deadline"]
        hb = (deadline - snap_t) / H1
        tag = version or ("last" if hb <= 12 else "24")
        gate("V4 snapshot age fits the version", 1.5 <= hb <= 12 if tag == "last" else 12 < hb <= 96, f"version {tag}, snapshot {hb:.1f} h before the deadline")
        v, info = {"last": "B", "24": "A"}[tag], json.loads((S.OUT / f"avail_{tag}.json").read_text())
        p = f"q{v.lower()}"
        k = (o["round"] == t).to_numpy()
        d = o[k]
        X2 = seen["X2"]
        e = pd.concat([d[KEY + ["round", "code", "was_home", "position", "kickoff_time"]], departed(d, boot, fixtures, t)], ignore_index=True)
        e["was_home"], e["kickoff_time"] = e.was_home.astype(bool), pd.to_datetime(e.kickoff_time, utc=True)
        sq, _ = squad0(e, boot, fixtures, deadline)                 # leaves the players of both kinds in seen['x']
        e = pd.concat([e, sq.reset_index(drop=True)[["fp"] + [c for c in sq if c.startswith("t_")]]], axis=1)
        e["kickoff_time"] = e.kickoff_time.dt.tz_localize(None)

        # snapshots: this one, and one of the same window about a day earlier
        x = S.snapshot_frame(boot, snap_t)
        gate("V4 snapshot is of this gameweek", x["round"].iloc[0] == t)
        day = [(abs((snap_t - s) / H1 - 24), s, g) for s, g in S.snapshot_list(snap_t - pd.Timedelta(hours=40)) if abs((snap_t - s) / H1 - 24) < 9]
        y = pd.DataFrame(columns=["element", "in1", "out1"], dtype=float)
        if day:
            _, s, g = min(day, key=lambda z: z[0])
            z = S.snapshot_frame(g(), s)
            if z["round"].iloc[0] == t:
                y, note["day_before"] = z[["element", "transfers_in_event", "transfers_out_event"]].set_axis(["element", "in1", "out1"], axis=1), str(s)

        # chance of playing per player for the network that is told the news
        fl = S.F92.flags(e[["element", "kickoff_time"]].merge(x, on="element", how="left").reset_index(drop=True)).c_k.to_numpy()
        now = dict(zip(zip(-e.fixture, seen["x"].player_id), fl))
        q = network(v, (lambda g, c, ids: np.array([now.get((g, i), np.nan) for i in ids])) if v == "B" else None)
        gate("V4 squad network has every team", note["teams_in_network"] == note["teams"], f"{note['teams_in_network']} of {note['teams']}")
        e = pd.concat([e, seen["x"][["player_id", "club"]].reset_index(drop=True)], axis=1).merge(q, on=["fixture", "player_id", "club"], how="left", validate="1:1").drop(columns=["player_id", "club"])

        m = pd.read_parquet(ROOT / "data" / "analysis" / "master.parquet", columns=KEY + ["code", "round", "kickoff_time", "started", "minutes"])
        m = m[(m.season == SEASON) & (m["round"] < t)].copy()
        m["kickoff_time"] = pd.to_datetime(m.kickoff_time, utc=True).dt.tz_localize(None)
        pf = S.past_flags(SEASON, boot, m, t)
        got = pf.groupby("round").k_last.apply(lambda z: z.notna().mean())
        note["weeks_with_flags"] = f"{int((got > .9).sum())} of {t - 1}"
        gate("V4 flags known before earlier deadlines", (got > .9).sum() >= .8 * (t - 1) and (t < 2 or got.get(t - 1, 0) > .9), note["weeks_with_flags"] + " gameweeks")
        I = S.availability_inputs(e, x, y, m, pf, tag, p).iloc[:len(d)]
        assert (I[KEY].to_numpy() == d[KEY].to_numpy()).all()
        cols = info["columns"]
        B = [c for c in cols if c.startswith("b_")]
        names = [c[2:] for c in B]
        X2 = X2.rename(columns={"b": "b"})
        gate("V4 inputs are the fitted ones", names == list(X2.columns) and set(cols) <= set(B) | set(I.columns), f"{len(cols)} inputs; fitted {info['created_utc']}")
        X = pd.concat([X2.set_axis(B, axis=1).astype(float), I.reset_index(drop=True)[[c for c in cols if c not in B]].astype(float)], axis=1)[cols]
        reg = (d.L180_log > np.log1p(5)).to_numpy()
        gate("V4 network output known for the regular players", X[p + "_s"][reg].notna().mean() > .95, f"{int(X[p + '_s'][reg].notna().sum())} of {int(reg.sum())}")
        ref = pd.DataFrame(info["ref"], index=["nan", "mean", "sd"]).T
        gap = (X.isna().mean() - ref.nan).sort_values()
        note["missing_more_than_in_training"] = {c: round(z, 2) for c, z in gap[gap > .15].items()}
        shift = ((X.mean() - ref["mean"]) / ref.sd.replace(0, np.nan)).drop(["b_season_progress", "b_five_subs"], errors="ignore")
        note["largest_shifts_sd"] = {c: round(shift[c], 2) for c in shift.abs().nlargest(8).index}

        P = S.tree_predict(S.load_npz(f"avail_{tag}"), X)
        on = (I.c_k.fillna(1) > 0).to_numpy()
        same = float(np.mean(~on == (d.flag_scale == 0).to_numpy()))
        gate("V4 ruled-out players are the ones the flag rule rules out", same == 1, f"{int((~on).sum())} players")
        g, gk = pd.factorize(d.fixture.astype(str) + d.was_home.astype(str))[0], (d.position == "GKP").to_numpy().astype(int)
        raw = np.bincount(g, P[:, 1] * on)
        master = pd.read_parquet(ROOT / "data" / "analysis" / "master.parquet", columns=["season", "fixture", "was_home", "five_subs", "started", "minutes"])
        Q = S.solve(P[:, 1] * on, P[:, 2] * on, gk, g, F26.sub_target(master, SEASON))
        keep, team = np.bincount(g, Q[:, 1] * gk), np.bincount(g, Q[:, 1])
        gate("V4 one goalkeeper and ten outfield starts per team", np.allclose(keep, 1, atol=1e-6) and np.allclose(team, 11, atol=1e-6), f"P(start) summed to {raw.min():.2f}-{raw.max():.2f} before")
        note["mean_abs_change_p_start_from_v3"] = round(float(np.abs(Q[:, 1] - d.p_start.to_numpy()).mean()), 4)
        o = o.copy()
        for i, c in enumerate(("p_none", "p_start", "p_sub")):
            o.loc[k, c + "_model"], o.loc[k, c] = P[:, i], Q[:, i]
        note.update(version=tag, snapshot_hours_before_deadline=round(hb, 2))
        seen["X"] = pd.concat([d[KEY].reset_index(drop=True), X], axis=1)
        return o

    def run(a):
        v3 = F26.apply_flags
        F26.apply_flags = lambda out, el, snap_t, t: apply_v4(v3(out, el, snap_t, t), el, snap_t, t)
        run0(a)

    def write(out, el, boot, fx, season, t, deadline, rounds, name, M, gates_, n_sub):
        F26.FORECASTS.mkdir(parents=True, exist_ok=True)
        write0(out, el, boot, fx, season, t, deadline, rounds, name, {**M, "tag": M["tag"].replace("v3", "v4") + "_" + note["version"]}, gates_ + gates, n_sub)
        seen["X"].to_parquet(F26.FORECASTS / f"inputs4_{season}_gw{t:02d}_{name}.parquet", index=False)
        (F26.FORECASTS / f"inputs4_{season}_gw{t:02d}_{name}.json").write_text(json.dumps(note, indent=1), encoding="utf-8")
        print(json.dumps(note, indent=1))

    F52.live_squad, F52.design, SQ.features, SQ.assemble, F49.forecast, F26.write = live_squad, design, features, assemble, run, write
    F52.forecast(args)


if __name__ == "__main__":
    main(sys.argv[1:])
