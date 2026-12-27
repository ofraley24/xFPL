"""Bias by probability: scorers / expected scorers, in bins of the forecast chance, for the goals model and the betting odds.
Backtest, 2024-25 and 2025-26: outfield starters with a price 24 h before the deadline. Model v2's chance given a start (research/86_goal_rates.py;
each season from a model fitted on earlier ones). The odds' margin is fitted on the other season, so neither side has seen the season it is
scored on. Writes data/forecasts/goal_bias.json, or --out. Assists have no such backtest (86 kept goals only)."""
import argparse, glob, json, sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(ROOT / "pipeline"))
import player_odds as PO
R, SE, K = ROOT / "data/research", ["2024-25", "2025-26"], ["season", "fixture", "element"]
EDGES = [0, .025, .05, .1, .15, .2, .3, .4, 1]


def bias(p, y, match, edges, rng, n=2000):
    """Per bin: mean chance, actual / expected and its 95% interval, resampling matches."""
    d = pd.DataFrame({"p": np.asarray(p, float), "y": np.asarray(y, float), "m": pd.factorize(np.asarray(match))[0]}); M = d.m.max() + 1
    d["b"] = pd.cut(d.p, edges, labels=False, include_lowest=True); w = rng.multinomial(M, np.full(M, 1 / M), n); out = []
    for b, x in d.groupby("b"):
        E, Y = np.bincount(x.m, x.p, M), np.bincount(x.m, x.y, M); e = w @ E; q = np.percentile((w @ Y)[e > 0] / e[e > 0], [2.5, 97.5])
        out.append({"lo": edges[int(b)], "hi": edges[int(b) + 1], "n": len(x), "p": round(x.p.mean(), 4), "ratio": round(x.y.sum() / x.p.sum(), 3), "ci": [round(v, 3) for v in q]})
    return out


def fit(z):
    return minimize(lambda t: -np.where(z.y > 0, np.log(-np.expm1(-np.exp(t[0] + t[1] * z.lr))), -np.exp(t[0] + t[1] * z.lr)).sum(), [0, 1], method="Nelder-Mead").x


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(ROOT / "data/forecasts/goal_bias.json")); o = ap.parse_args()
    b = pd.read_parquet(R / "props_books.parquet"); b = b[(b.mkt == "g") & b.season.isin(SE)]
    b = b.assign(lr=np.log(-np.log1p(-b.ip.clip(upper=.95))) - b.book.map(PO.OFFSET["g"])).groupby(K, as_index=False).lr.mean()
    x = pd.concat([pd.read_parquet(f) for s in SE for f in glob.glob(str(R / f"goals_v2_{s}_*.parquet"))])
    m = pd.read_parquet(R / "master_prep.parquet", columns=K + ["goals_scored"], filters=[("season", "in", SE)])
    x = x[(x.started == 1) & (x.position != "GKP")]; starts = len(x); x = x.merge(m, on=K).merge(b, on=K); assert not x.duplicated(K).any()
    x["y"] = (x.goals_scored > 0).astype(float); x["model"] = -np.expm1(-x.e_goals_start); x["odds"] = np.nan
    for s in SE:
        t = fit(x[x.season != s]); i = x.season == s; x.loc[i, "odds"] = -np.expm1(-np.exp(t[0] + t[1] * x.loc[i, "lr"]))
    rng = np.random.default_rng(1); match = x.season + x.fixture.astype(str)
    out = {"seasons": SE, "n": len(x), "scorers": int(x.y.sum()), **{w: bias(x[w], x.y, match, EDGES, rng) for w in ("model", "odds")}}
    ll = lambda p, z: -(z.y * np.log(p) + (1 - z.y) * np.log1p(-p)).mean()
    print(f"{starts} starts, {len(x)} priced; expected", x[["model", "odds", "y"]].sum().round(0).to_dict(), {s: [round(ll(z[w].clip(1e-4, .99), z), 4) for w in ("model", "odds")] for s, z in x.groupby("season")})
    for w in ("model", "odds"):
        print(w, *[f"\n  {r['lo']:.3f}-{r['hi']:.3f} n {r['n']:5d} p {r['p']:.3f} ratio {r['ratio']:.2f} {r['ci']}" for r in out[w]])
    Path(o.out).write_text(json.dumps(out, separators=(",", ":")), encoding="utf8")


if __name__ == "__main__":
    main()
