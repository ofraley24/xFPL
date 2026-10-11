#!/usr/bin/env python3
"""
Two things: a clean holdout test, and a disciplined interaction search.

PART 1 -- 2025-26 AS A TRUE HOLDOUT. The xG-share lay rule was discovered
and tuned on 2021-2024. The 2025-26 lineup data did not exist when the rule
was specified, and the market timeline already covered that season, so it is
the strongest test available: a season that could not have influenced the
rule in any way. Nothing about the rule is re-tuned here.

PART 2 -- INTERACTIONS, CAREFULLY. The hypothesis is that the edge lives in
more specific situations: high xG share AND a weak defence opposite, say.
That is plausible, but interactions multiply the search space, and a scan
over cells will manufacture findings from noise. So:

  - FIVE interactions are pre-specified below and no others are looked at;
  - each is tested as a proper interaction TERM in a regression that already
    contains the market price and both main effects, not as a cell scan;
  - anything significant is then required to survive walk-forward, and then
    on the 2025-26 holdout, before it counts.

The opponent defensive rating is built as a lagged EWMA of the expected
goals a team has conceded (the model's lambda assigned to its opponents),
so it is strictly pre-match.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

COMMISSION = 0.05
rng = np.random.default_rng(31)
HOLDOUT = 2025          # season label for 2025-26


def lg(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def boot(v, g, n=2000):
    s = pd.Series(v).groupby(g)
    su, cn = s.sum().values, s.count().values
    i = np.arange(len(su))
    o = []
    for _ in range(n):
        k = rng.choice(i, len(i), replace=True)
        c = cn[k].sum()
        o.append(su[k].sum() / c if c else np.nan)
    return np.nanpercentile(o, [2.5, 97.5])


def lay(s):
    return np.where(s.scored == 1, -(s.p_t45 - 1), 1.0 * (1 - COMMISSION))


def build_opp_defence():
    """Lagged EWMA of expected goals conceded, per team."""
    wf = pd.read_csv("walk_forward_predictions.csv", parse_dates=["date"])
    wf = wf[wf.league == "EPL"].sort_values("date")
    rows = []
    for r in wf.itertuples():
        rows.append({"date": r.date, "team": r.home_team, "conceded": r.mu})
        rows.append({"date": r.date, "team": r.away_team, "conceded": r.lam})
    c = pd.DataFrame(rows).sort_values("date")
    c["def_rating"] = (c.groupby("team", sort=False)["conceded"]
                       .transform(lambda s: s.shift(1)
                                  .ewm(halflife=10, min_periods=3).mean()))
    return c


def main():
    d = pd.read_csv("starters_market_bias.csv")
    d["mdate"] = pd.to_datetime(d.mdate)
    d["season"] = np.where(d.mdate.dt.month >= 8, d.mdate.dt.year,
                           d.mdate.dt.year - 1)
    d = d.sort_values("mdate")

    # ---- opponent defensive rating, strictly lagged
    cd = build_opp_defence()
    shots = pd.read_csv("/mnt/user-data/uploads/Betting model data/understat/"
                        "EPL_shots.csv", usecols=["match_id", "h_team", "a_team"])
    mm = shots.groupby("match_id").first()
    d["h_team_us"] = d.match_id.map(mm.h_team)
    d["a_team_us"] = d.match_id.map(mm.a_team)
    # the player's own team: team column is FBref spelling, so use is_home
    d["opp_team"] = np.where(d.get("is_home", True), d.a_team_us, d.h_team_us)
    cd_key = cd.dropna(subset=["def_rating"]).sort_values("date")
    d = pd.merge_asof(d.sort_values("mdate"), cd_key[["date", "team", "def_rating"]],
                      left_on="mdate", right_on="date", left_by="opp_team",
                      right_by="team", direction="backward",
                      allow_exact_matches=False)
    d = d.rename(columns={"def_rating": "opp_def"})
    print(f"rows {len(d):,}, opponent defensive rating present for "
          f"{d.opp_def.notna().mean():.1%}")
    d = d[d.opp_def.notna()].copy()
    d["match_total"] = d.lam_team + d.opp_def

    # ---------------------------------------------------------- walk-forward
    rows = []
    for s in sorted(d.season.unique()):
        tr, te = d[d.season < s], d[d.season == s]
        if len(tr) < 3000 or len(te) < 200:
            continue
        clf = LogisticRegression(max_iter=1000, C=1e6).fit(
            np.column_stack([lg(tr.imp45), lg(tr.p_new)]), tr.scored)
        t = te.copy()
        t["p_blend"] = clf.predict_proba(
            np.column_stack([lg(te.imp45), lg(te.p_new)]))[:, 1]
        rows.append(t)
    W = pd.concat(rows)
    W["band"] = pd.cut(W.p_t45, [1, 3, 5, 8, 12, 20, 1000])
    W["share_q"] = W.groupby("band", observed=True)["xg_share"].transform(
        lambda s: pd.qcut(s, 5, labels=False, duplicates="drop"))

    print()
    print("=" * 78)
    print("PART 1.  THE RULE ON 2025-26, A SEASON IT NEVER SAW")
    print("=" * 78)
    print("  rule: lay starters, odds 3-12, bottom xG-share quintile of band")
    R = W[(W.p_t45 >= 3) & (W.p_t45 < 12) & (W.share_q == 0)]
    base = W[(W.p_t45 >= 3) & (W.p_t45 < 12)]
    print(f"  {'season':<10}{'n':>6}{'ROI':>9}{'95% CI':>22}{'strike':>8}"
          f"{'implied':>9}{'baseline':>10}")
    for s in sorted(R.season.unique()):
        g, gb = R[R.season == s], base[base.season == s]
        if len(g) < 25:
            continue
        r = lay(g)
        lo, hi = boot(r, g.match_id.values)
        tag = "  <- HOLDOUT" if s == HOLDOUT else ""
        print(f"  {s:<10}{len(g):>6,}{r.mean():>+9.2%}"
              f"{f'[{lo:+.2%}, {hi:+.2%}]':>22}{g.scored.mean():>8.4f}"
              f"{g.imp45.mean():>9.4f}{lay(gb).mean():>+10.2%}{tag}")
    r = lay(R)
    lo, hi = boot(r, R.match_id.values)
    print(f"  {'ALL':<10}{len(R):>6,}{r.mean():>+9.2%}"
          f"{f'[{lo:+.2%}, {hi:+.2%}]':>22}{R.scored.mean():>8.4f}"
          f"{R.imp45.mean():>9.4f}{lay(base).mean():>+10.2%}")

    # ------------------------------------------------------- PART 2
    print()
    print("=" * 78)
    print("PART 2.  FIVE PRE-SPECIFIED INTERACTIONS WITH xG SHARE")
    print("=" * 78)
    print("  outcome ~ logit(market) + share + Z + share:Z")
    print("  the interaction coefficient is the test. Nothing else is looked at.")
    print()
    INTER = [("opponent defensive rating (weak D)", "opp_def"),
             ("own team lambda", "lam_team"),
             ("expected minutes", "exp_min_new"),
             ("expected match total", "match_total"),
             ("playing at home", "is_home")]
    y = d.scored.values
    mids = d.match_id.values
    sh = ((d.xg_share - d.xg_share.mean()) / d.xg_share.std()).values
    print(f"  {'interaction':<38}{'coef':>9}{'95% CI':>24}")
    hits = []
    for name, col in INTER:
        z = d[col].astype(float).values
        z = (z - z.mean()) / (z.std() + 1e-12)
        X = np.column_stack([lg(d.imp45.values), sh, z, sh * z])
        c = LogisticRegression(max_iter=1000, C=1e6).fit(X, y).coef_[0][3]
        uniq = np.unique(mids)
        pos = {k: np.where(mids == k)[0] for k in uniq}
        cs = []
        for _ in range(300):
            k = rng.choice(uniq, len(uniq), replace=True)
            m = np.concatenate([pos[x] for x in k])
            try:
                cs.append(LogisticRegression(max_iter=300, C=1e6)
                          .fit(X[m], y[m]).coef_[0][3])
            except Exception:
                pass
        lo_, hi_ = np.percentile(cs, [2.5, 97.5])
        star = "  *" if lo_ > 0 or hi_ < 0 else ""
        if star:
            hits.append((name, col))
        print(f"  {name:<38}{c:>+9.4f}{f'[{lo_:+.4f}, {hi_:+.4f}]':>24}{star}")

    print()
    print(f"  {len(hits)} of {len(INTER)} interactions significant. At 5% one")
    print("  false positive in five is roughly a 1-in-4 event, so any hit must")
    print("  now survive a betting test, walk-forward and on the holdout.")

    # -------------------------------------------- does any hit pay?
    print()
    print("=" * 78)
    print("PART 3.  DOES SPLITTING THE RULE BY OPPONENT DEFENCE PAY?")
    print("=" * 78)
    print("  the hypothesis: the lay is strongest when the low-share player")
    print("  faces a STRONG defence (low conceded), weakest against a leaky one.")
    W["opp_def_q"] = pd.qcut(W.opp_def, 3, labels=["strong D", "mid", "weak D"])
    print(f"  {'opponent D':<14}{'n':>6}{'ROI':>9}{'95% CI':>22}{'strike':>8}"
          f"{'implied':>9}")
    for q, g in R.groupby(W.loc[R.index, "opp_def_q"], observed=True):
        if len(g) < 60:
            continue
        r = lay(g)
        lo_, hi_ = boot(r, g.match_id.values)
        print(f"  {str(q):<14}{len(g):>6,}{r.mean():>+9.2%}"
              f"{f'[{lo_:+.2%}, {hi_:+.2%}]':>22}{g.scored.mean():>8.4f}"
              f"{g.imp45.mean():>9.4f}")

    print()
    print("  and the mirror: BACKING high share against a weak defence")
    hi_share = W[(W.p_t45 >= 3) & (W.p_t45 < 12) & (W.share_q == 4)]
    for q, g in hi_share.groupby("opp_def_q", observed=True):
        if len(g) < 60:
            continue
        rb = np.where(g.scored == 1, (g.p_t45 - 1) * (1 - COMMISSION), -1.0)
        lo_, hi_ = boot(rb, g.match_id.values)
        print(f"  {str(q):<14}{len(g):>6,}{rb.mean():>+9.2%}"
              f"{f'[{lo_:+.2%}, {hi_:+.2%}]':>22}{g.scored.mean():>8.4f}"
              f"{g.imp45.mean():>9.4f}   (BACK)")

    W.to_csv("walkforward_starters_v2.csv", index=False)
    print("\nsaved -> walkforward_starters_v2.csv")


if __name__ == "__main__":
    main()
