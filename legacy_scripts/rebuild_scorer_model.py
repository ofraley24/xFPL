#!/usr/bin/env python3
"""
Rebuild the anytime-goalscorer model on real team sheets.

WHAT CHANGES, PRECISELY. The model has four inputs; only the last two move.

  1. team lambda            UNCHANGED -- walk-forward match model
  2. player shot rates      UNCHANGED -- EB-shrunk lagged Understat npxG
  3. WHO IS IN THE SQUAD    was: the players who turned out to APPEAR
                            now: the 20 actually named on the team sheet
  4. EXPECTED MINUTES       was: hardcoded priors + an ESTIMATED start
                                 probability, with no unused-sub atom
                            now: start/bench status KNOWN from the sheet,
                                 minutes from the constrained player-level
                                 model, zero atom included

Change 3 removes the row-selection leak (leakage-audit.md) and change 4
removes the denominator leak (denominator-leak.md). They are not cosmetic:
the old denominator summed ~14.3 players who hindsight had already narrowed
to those who played, each credited with inflated exposure.

WHY T-45 IS THE HONEST BENCHMARK. Using the real team sheet means the model
cannot be priced before team sheets publish, around T-60. So it is scored
against the T-45 price, not the closing price. Anything else would compare
a post-team-sheet model with a pre-team-sheet market and call the timing
difference an edge.

BOTH MODELS ARE COMPUTED ON IDENTICAL ROWS so the comparison isolates the
change rather than the sample.
"""
import json
import warnings

import numpy as np
import pandas as pd

from player_layer import (decompose_team_lambda, ScorerEngine,
                          MinutesDistribution, EMPIRICAL_START_MINUTES,
                          EMPIRICAL_SUB_MINUTES, POSITION_PRIORS,
                          SHOT_VOLUME_PRIOR_STRENGTH, SHOT_QUALITY_PRIOR_STRENGTH,
                          eb_shrink_rate, eb_shrink_mean)

warnings.filterwarnings("ignore")

US = "/mnt/user-data/uploads/Betting model data/understat"
MIN = "/home/claude/work/minutes"
CW = "/home/claude/work/crosswalk"
HL_SHOOT, HL_MINS = 540, 120

# must match build_minutes_distributions.discretise(), which bins on
# range(0, 100, 5) -> 19 buckets with midpoints 2.5 .. 92.5
BINS = np.array([2.5, 7.5, 12.5, 17.5, 22.5, 27.5, 32.5, 37.5, 42.5, 47.5,
                 52.5, 57.5, 62.5, 67.5, 72.5, 77.5, 82.5, 87.5, 92.5])

engine = ScorerEngine("poisson")
start_m = np.array(EMPIRICAL_START_MINUTES[0]); start_p = np.array(EMPIRICAL_START_MINUTES[1])
sub_m = np.array(EMPIRICAL_SUB_MINUTES[0]); sub_p = np.array(EMPIRICAL_SUB_MINUTES[1])


# ------------------------------------------------------------- player rates
def build_rate_pool():
    """Lagged, EB-shrunk shot rates per player, as an as-of snapshot table.

    A squad member who did not appear has no Understat row for that match,
    so his rate must come from his most recent PRIOR row. That is what makes
    it possible to price unused subs at all.
    """
    shots = pd.read_csv(f"{US}/EPL_shots.csv")
    pms = pd.read_csv(f"{US}/EPL_player_match_stats.csv")
    md = shots.groupby("match_id")["date"].first()
    pms["date"] = pd.to_datetime(pms["match_id"].map(md))

    npsh = shots[shots.situation != "Penalty"]
    agg = (npsh.groupby(["match_id", "player_id"])
           .agg(np_shots=("shot_id", "count"), npxg=("xG", "sum")).reset_index())
    pms = pms.merge(agg, on=["match_id", "player_id"], how="left")
    pms[["np_shots", "npxg"]] = pms[["np_shots", "npxg"]].fillna(0)
    pen = (shots[shots.situation == "Penalty"]
           .groupby(["match_id", "player_id"]).size().rename("pen_att").reset_index())
    pms = pms.merge(pen, on=["match_id", "player_id"], how="left")
    pms["pen_att"] = pms.pen_att.fillna(0)
    pms["started"] = pms["position"] != "Sub"
    pms["scored"] = (pms.goals > 0).astype(int)

    POS_MAP = {'GK': 'GK', 'DC': 'DF', 'DL': 'DF', 'DR': 'DF',
               'DMC': 'MF', 'DML': 'MF', 'DMR': 'MF', 'MC': 'MF',
               'ML': 'MF', 'MR': 'MF', 'AMC': 'AM', 'AML': 'AM', 'AMR': 'AM',
               'FW': 'FW', 'FWL': 'FW', 'FWR': 'FW'}
    pms["pb"] = pms["position"].map(POS_MAP)
    modal = (pms[pms.pb.notna()].groupby("player_id")["pb"]
             .agg(lambda s: s.value_counts().idxmax()))
    pms["player_position"] = pms.player_id.map(modal).fillna("UNK")

    pms = pms.sort_values(["player_id", "date"]).reset_index(drop=True)
    g = pms.groupby("player_id", group_keys=False)
    ewm = lambda c, hl: g.apply(
        lambda x: x[c].ewm(halflife=pd.Timedelta(days=hl), times=x["date"]).mean().shift(1))
    pms["h_npxg"] = ewm("npxg", HL_SHOOT)
    pms["h_shots"] = ewm("np_shots", HL_SHOOT)
    pms["h_mins_shoot"] = ewm("time", HL_SHOOT)
    pms["h_start"] = ewm("started", HL_MINS)
    pms["h_pen_att"] = ewm("pen_att", 365)
    return pms


def player_rate(h_shots, h_npxg, h_mins_shoot, pos):
    pr = POSITION_PRIORS.get(pos, POSITION_PRIORS["UNK"])
    exposure = h_mins_shoot / 90.0
    s90 = eb_shrink_rate(h_shots, exposure, pr["shots_per_90"], SHOT_VOLUME_PRIOR_STRENGTH)
    q = (h_npxg / h_shots) if h_shots > 0 else pr["npxg_per_shot"]
    q = eb_shrink_mean(q, h_shots, pr["npxg_per_shot"], SHOT_QUALITY_PRIOR_STRENGTH)
    return s90 * q


# --------------------------------------------------------- minutes as dists
def dist_new(is_starter, exp_min, shape_start, shape_bench, cond_mean):
    """Minutes distribution whose MEAN is the constrained estimate.

    Starters: keep the measured shape, scale the minute axis to hit the
    target mean (capped at 90). Bench: keep the measured conditional shape
    and move the zero atom, which is the parameter that actually varies
    between a rested first-choice striker and a fourth-choice teenager.
    """
    if is_starter:
        base = shape_start
        m = BINS.copy()
        hm = float(np.dot(m, base))
        if hm > 0:
            f = np.clip(exp_min / hm, 0.3, 90.0 / max(m.max(), 1e-9))
            m = np.clip(m * f, 0, 90)
        return m, base
    p = float(np.clip(exp_min / max(cond_mean, 1e-9), 0.0, 1.0))
    mins = np.concatenate([[0.0], BINS])
    probs = np.concatenate([[1 - p], p * shape_bench])
    return mins, probs


def main():
    print("building lagged player rates ...", flush=True)
    pms = build_rate_pool()
    feat = pms[["player_id", "date", "h_npxg", "h_shots", "h_mins_shoot",
                "h_start", "h_pen_att", "player_position"]].dropna(
        subset=["h_mins_shoot"]).sort_values("date")

    print("loading team sheets and constrained minutes ...", flush=True)
    lu = pd.read_csv(f"{CW}/lineups_resolved.csv")
    lu["date"] = pd.to_datetime(lu["date"])
    cm = pd.read_csv(f"{MIN}/constrained_minutes.csv")
    lu = lu.merge(cm[["game_id", "team", "player", "exp_constrained",
                      "exp_posera", "pos_b"]],
                  on=["game_id", "team", "player"], how="inner")
    lu = lu[lu.player_id.notna() & lu.match_id.notna()].copy()
    lu["player_id"] = lu.player_id.astype(int)
    lu["match_id"] = lu.match_id.astype(int)
    era = pd.read_csv(f"{MIN}/lineups_with_era.csv",
                      usecols=["game_id", "team", "player", "era"])
    lu = lu.merge(era, on=["game_id", "team", "player"], how="left")
    print(f"  squad rows with ids: {len(lu):,}")

    hist = json.load(open(f"{MIN}/minutes_distributions.json"))

    def shp(kind, era_, pos, default):
        k = f"{era_}|{pos}"
        h = hist.get(kind, {}).get(k, {}).get("hist")
        if h is None or sum(h) <= 0:
            return default
        a = np.array(h, dtype=float)
        return a / a.sum()

    dflt_start = start_p / start_p.sum()
    dflt_bench = np.ones(len(BINS)) / len(BINS)

    # conditional sub-minutes mean by era x position, for the bench decomposition
    lw = pd.read_csv(f"{MIN}/lineups_with_era.csv")
    condmean = (lw[(~lw.is_starter) & (lw.minutes_played > 0)]
                .groupby(["era", "pos_b"]).minutes_played.mean().to_dict())
    condmean_g = lw[(~lw.is_starter) & (lw.minutes_played > 0)].minutes_played.mean()

    # ---- team lambdas
    wf = pd.read_csv("walk_forward_predictions.csv", parse_dates=["date"])
    wf = wf[wf.league == "EPL"]
    shots = pd.read_csv(f"{US}/EPL_shots.csv", usecols=["match_id", "date", "h_team"])
    mmeta = shots.groupby("match_id").first()
    lam_key = {mid: (pd.Timestamp(r.date).date(), r.h_team)
               for mid, r in mmeta.iterrows()}
    pk = wf.assign(_d=wf.date.dt.date).set_index(["_d", "home_team"])

    # ---- as-of feature snapshot for every squad member
    print("attaching as-of lagged features ...", flush=True)
    lu = lu.sort_values("date")
    snap = pd.merge_asof(lu[["date", "player_id", "match_id", "team", "game_id",
                             "player", "is_starter", "minutes_played",
                             "exp_constrained", "exp_posera", "pos_b", "era",
                             "is_home"]].sort_values("date"),
                         feat.sort_values("date"),
                         on="date", by="player_id", direction="backward",
                         allow_exact_matches=False)
    snap = snap[snap.h_mins_shoot.notna() & (snap.h_mins_shoot > 5)].copy()
    print(f"  priceable squad rows: {len(snap):,} "
          f"({snap.is_starter.mean():.1%} starters)")

    snap["rate"] = [player_rate(r.h_shots, r.h_npxg, r.h_mins_shoot, r.player_position)
                    for r in snap.itertuples()]

    # ---- per team-match: both denominators, both sets of probabilities
    print("projecting ...", flush=True)
    out = []
    n_done = 0
    for (mid, team), grp in snap.groupby(["match_id", "team"], sort=False):
        key = lam_key.get(mid)
        if key is None or key not in pk.index:
            continue
        p = pk.loc[key]
        if isinstance(p, pd.DataFrame):
            p = p.iloc[0]
        lam = p.lam if grp.is_home.iloc[0] else p.mu
        dec = decompose_team_lambda(float(lam))
        era_ = grp.era.iloc[0]

        # ---------- NEW: real squad, constrained minutes, known status
        mds_new, tot_new = {}, 0.0
        for r in grp.itertuples():
            cm_ = condmean.get((era_, r.pos_b), condmean_g)
            m, pr_ = dist_new(bool(r.is_starter), float(r.exp_constrained),
                              shp("start", era_, r.pos_b, dflt_start),
                              shp("bench_minutes", era_, r.pos_b, dflt_bench),
                              cm_)
            mds_new[r.player_id] = (m, pr_)
            tot_new += r.rate * float(np.dot(m, pr_)) / 90.0

        # ---------- OLD: appeared-only squad, prior minutes, estimated status
        app = grp[grp.minutes_played > 0]
        mds_old, tot_old = {}, 0.0
        for r in app.itertuples():
            ps = float(np.clip(r.h_start, 0.02, 0.98))
            md = MinutesDistribution.from_mixture(ps, 1 - ps, start_m, start_p,
                                                  sub_m, sub_p)
            mds_old[r.player_id] = md
            tot_old += r.rate * md.expected_minutes / 90.0

        if tot_new <= 0:
            continue

        # penalties, allocated on the same squad in each case
        def pen_lambdas(rows, expmin):
            w = {r.player_id: max(float(r.h_pen_att), 0.0) * expmin[r.player_id] / 90.0
                 for r in rows.itertuples()}
            s = sum(w.values())
            return {k: (dec.lambda_pen * v / s if s > 0 else 0.0) for k, v in w.items()}

        em_new = {pid: float(np.dot(m, pr_)) for pid, (m, pr_) in mds_new.items()}
        pl_new = pen_lambdas(grp, em_new)
        if tot_old > 0:
            em_old = {pid: md.expected_minutes for pid, md in mds_old.items()}
            pl_old = pen_lambdas(app, em_old)

        norm_new = dec.lambda_openplay / tot_new
        norm_old = dec.lambda_openplay / tot_old if tot_old > 0 else np.nan

        for r in grp.itertuples():
            pid = r.player_id
            m, pr_ = mds_new[pid]
            fe = em_new[pid] / 90.0
            lp90 = (pl_new[pid] / fe) if fe > 0 else 0.0
            lam90 = r.rate * norm_new + lp90
            p_new = float(sum(pp * engine.p_at_least_one(lam90 * mm / 90.0)
                              for mm, pp in zip(m, pr_)))

            p_old = np.nan
            if pid in mds_old and tot_old > 0:
                md = mds_old[pid]
                fo = md.expected_minutes / 90.0
                lpo = (pl_old[pid] / fo) if fo > 0 else 0.0
                lo90 = r.rate * norm_old + lpo
                p_old = float(sum(pp * engine.p_at_least_one(lo90 * mm / 90.0)
                                  for mm, pp in zip(md.minutes, md.probs)))

            out.append({"match_id": mid, "player_id": pid, "player": r.player,
                        "team": team, "is_starter": bool(r.is_starter),
                        "pos_b": r.pos_b, "era": era_,
                        "minutes_played": r.minutes_played,
                        "scored": int(r.minutes_played > 0 and False),  # filled later
                        "exp_min_new": em_new[pid],
                        "exp_min_old": (mds_old[pid].expected_minutes
                                        if pid in mds_old else np.nan),
                        "p_new": p_new, "p_old": p_old,
                        "norm_new": norm_new, "norm_old": norm_old,
                        "squad_n_new": len(grp), "squad_n_old": len(app)})
        n_done += 1
        if n_done % 1500 == 0:
            print(f"   {n_done:,} team-matches", flush=True)

    R = pd.DataFrame(out)
    # real outcome from Understat
    sc = pms[["match_id", "player_id", "scored"]].drop_duplicates(
        ["match_id", "player_id"])
    R = R.drop(columns="scored").merge(sc, on=["match_id", "player_id"], how="left")
    R["scored"] = R.scored.fillna(0).astype(int)   # squad members with no row never played
    R.to_csv("rebuilt_scorer_predictions.csv", index=False)

    print(f"\nrows {len(R):,}  team-matches {n_done:,}  "
          f"matches {R.match_id.nunique():,}")
    print(f"  priced by NEW only (old model had no row): "
          f"{R.p_old.isna().sum():,} ({R.p_old.isna().mean():.1%})")
    print(f"  mean p_new {R.p_new.mean():.4f}   mean p_old "
          f"{R.p_old.mean():.4f}   base rate {R.scored.mean():.4f}")
    print(f"  denominator size: new {R.squad_n_new.mean():.1f} "
          f"vs old {R.squad_n_old.mean():.1f} players")
    print("\nsaved -> rebuilt_scorer_predictions.csv")


if __name__ == "__main__":
    main()
