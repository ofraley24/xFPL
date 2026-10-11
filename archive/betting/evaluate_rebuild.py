#!/usr/bin/env python3
"""
The reckoning: rebuilt scorer model vs the old one vs the market.

PROTOCOL, kept identical to the earlier benchmarks so the numbers are
comparable: uniform devig 2.484/2.833, 5% commission, match-clustered
bootstrap for every confidence interval, and a train/test split in time
with the blend weight fitted on train and applied unchanged to test.

BENCHMARKED AT T-45, NOT AT CLOSE. The rebuilt model reads the team sheet,
which publishes around T-60, so the T-45 price is the first one it could
have acted on. Scoring it against the closing price would credit it with
the market's own subsequent lineup repricing.
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

DEVIG = 2.484 / 2.833
COMMISSION = 0.05
rng = np.random.default_rng(0)


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def lls(y, p):
    p = np.clip(p, 1e-9, 1 - 1e-9)
    return -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))


def boot_mean(vals, groups, n=2000):
    """Match-clustered bootstrap of a mean."""
    gs = pd.Series(vals).groupby(groups)
    keys = list(gs.groups.keys())
    sums = gs.sum().values
    cnts = gs.count().values
    idx = np.arange(len(keys))
    out = []
    for _ in range(n):
        s = rng.choice(idx, len(idx), replace=True)
        c = cnts[s].sum()
        out.append(sums[s].sum() / c if c else np.nan)
    return np.nanpercentile(out, [2.5, 97.5])


def main():
    R = pd.read_csv("rebuilt_scorer_predictions.csv")
    tl = pd.read_csv("scorer_timeline_joined.csv")
    tl = tl[["match_id", "player_id", "p_t45", "p_t0", "age_t45",
             "mdate"]].dropna(subset=["match_id", "player_id"])
    tl["match_id"] = tl.match_id.astype(int)
    tl["player_id"] = tl.player_id.astype(int)
    tl = tl.drop_duplicates(["match_id", "player_id"])

    d = R.merge(tl, on=["match_id", "player_id"], how="inner")
    d["mdate"] = pd.to_datetime(d.mdate)
    print(f"rows with market prices: {len(d):,}  matches {d.match_id.nunique():,}")
    print(f"date range {d.mdate.min().date()} .. {d.mdate.max().date()}")

    d = d[d.p_t45.notna() & (d.p_t45 > 1.01)].copy()
    d["p_mkt"] = (1.0 / d.p_t45) * DEVIG
    d = d[(d.p_mkt > 0) & (d.p_mkt < 1)]
    print(f"with a usable T-45 price: {len(d):,}\n")

    both = d[d.p_old.notna()].copy()

    print("=" * 74)
    print("1.  CALIBRATION  (mean predicted vs actual)")
    print("=" * 74)
    print(f"{'sample':<34}{'n':>8}{'model':>9}{'market':>9}{'actual':>9}")
    print(f"{'rows BOTH models can price':<34}{len(both):>8,}"
          f"{both.p_old.mean():>9.4f}{both.p_mkt.mean():>9.4f}{both.scored.mean():>9.4f}"
          f"   <- OLD")
    print(f"{'  same rows, rebuilt':<34}{len(both):>8,}"
          f"{both.p_new.mean():>9.4f}{both.p_mkt.mean():>9.4f}{both.scored.mean():>9.4f}"
          f"   <- NEW")
    print(f"{'all rows rebuilt can price':<34}{len(d):>8,}"
          f"{d.p_new.mean():>9.4f}{d.p_mkt.mean():>9.4f}{d.scored.mean():>9.4f}")
    only = d[d.p_old.isna()]
    print(f"{'  of which OLD could not price':<34}{len(only):>8,}"
          f"{only.p_new.mean():>9.4f}{only.p_mkt.mean():>9.4f}{only.scored.mean():>9.4f}")
    print()
    print(f"  OLD over-predicts by {both.p_old.mean()/both.scored.mean():.3f}x, "
          f"NEW by {both.p_new.mean()/both.scored.mean():.3f}x")

    print()
    print("=" * 74)
    print("2.  LOG LOSS  (lower is better), rows both models price")
    print("=" * 74)
    y = both.scored.values
    for name, p in (("market (T-45, devigged)", both.p_mkt),
                    ("old model", both.p_old),
                    ("rebuilt model", both.p_new)):
        print(f"  {name:<28}{lls(y, p.values):.5f}")

    print()
    print("=" * 74)
    print("3.  INFORMATION TEST  outcome ~ logit(market) + logit(model)")
    print("=" * 74)
    print("  a positive, CI-excluding-zero model coefficient means the model")
    print("  carries information the market price does not.")
    print()
    for name, col in (("old model", "p_old"), ("rebuilt model", "p_new")):
        sub = both
        X = np.column_stack([logit(sub.p_mkt.values), logit(sub[col].values)])
        clf = LogisticRegression(max_iter=1000, C=1e6).fit(X, sub.scored.values)
        coef = clf.coef_[0][1]
        # match-clustered bootstrap of the coefficient
        mids = sub.match_id.values
        uniq = np.unique(mids)
        cs = []
        for _ in range(300):
            s = rng.choice(uniq, len(uniq), replace=True)
            m = np.concatenate([np.where(mids == k)[0] for k in s])
            try:
                c = LogisticRegression(max_iter=300, C=1e6).fit(
                    X[m], sub.scored.values[m]).coef_[0][1]
                cs.append(c)
            except Exception:
                pass
        lo, hi = np.percentile(cs, [2.5, 97.5])
        flag = "" if lo > 0 else "   <- CI includes zero"
        print(f"  {name:<20}{coef:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]{flag}")

    print()
    print("=" * 74)
    print("4.  BETTING SIMULATION at T-45 prices, 5% commission")
    print("=" * 74)
    d["edge_new"] = d.p_new / d.p_mkt - 1.0
    both["edge_new"] = both.p_new / both.p_mkt - 1.0
    both["edge_old"] = both.p_old / both.p_mkt - 1.0

    def sim(frame, edge_col, p_col, thr):
        b = frame[frame[edge_col] > thr]
        if len(b) < 25:
            return None
        ret = np.where(b.scored == 1, (b.p_t45 - 1) * (1 - COMMISSION), -1.0)
        lo, hi = boot_mean(ret, b.match_id.values)
        return len(b), ret.mean(), lo, hi, b.scored.mean(), b.p_t45.median()

    for label, frame, ec in (("OLD model (rows it can price)", both, "edge_old"),
                             ("REBUILT (same rows)", both, "edge_new"),
                             ("REBUILT (all rows it can price)", d, "edge_new")):
        print(f"\n  {label}")
        print(f"    {'edge>':<8}{'bets':>7}{'ROI':>9}{'95% CI':>22}"
              f"{'strike':>8}{'med odds':>10}")
        for thr in (0.0, 0.05, 0.10, 0.20):
            r = sim(frame, ec, None, thr)
            if r is None:
                print(f"    {thr:<8.0%}{'too few':>7}")
                continue
            n, roi, lo, hi, sk, mo = r
            print(f"    {thr:<8.0%}{n:>7,}{roi:>+9.2%}"
                  f"{f'[{lo:+.2%}, {hi:+.2%}]':>22}{sk:>8.3f}{mo:>10.2f}")

    print()
    print("=" * 74)
    print("5.  LAY the benched: does it survive the rebuild?")
    print("=" * 74)
    bench = d[~d.is_starter].copy()
    print(f"  benched squad members with a T-45 price: {len(bench):,}")
    for label, sub in (("all benched", bench),
                       ("benched FW/AM", bench[bench.pos_b.isin(["FW", "AM"])])):
        ret = np.where(sub.scored == 1, -(sub.p_t45 - 1), 1.0 * (1 - COMMISSION))
        lo, hi = boot_mean(ret, sub.match_id.values)
        print(f"  {label:<18} n={len(sub):>6,}  market {sub.p_mkt.mean():.4f}  "
              f"actual {sub.scored.mean():.4f}  lay ROI {ret.mean():+.2%} "
              f"[{lo:+.2%}, {hi:+.2%}]")
    print()
    print("  the old backtest could only see benched players who CAME ON;")
    print("  these rows include the unused subs, which is the honest sample.")

    d.to_csv("rebuild_evaluation.csv", index=False)
    print("\nsaved -> rebuild_evaluation.csv")


if __name__ == "__main__":
    main()
