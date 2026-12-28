"""Bias by probability: actual / expected scorers and assisters, in bins of the forecast chance, for the model and the betting odds.
Backtest, 2024-25 and 2025-26: outfield starters with a price 24 h before the deadline. Model v2's chance given a start (research/86_goal_rates.py and 115_assist_rates.py;
each season from a model fitted on earlier ones). The odds' margin is fitted on the other season, so neither side has seen the season it is
scored on. Writes data/forecasts/goal_bias.json, or --out."""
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


def market(k, col, y, files):
    """Priced outfield starters with the model's chance and the odds' (margin fitted on the other season)."""
    b = pd.read_parquet(R / "props_books.parquet"); b = b[(b.mkt == k) & b.season.isin(SE)]
    b = b.assign(lr=np.log(-np.log1p(-b.ip.clip(upper=.95))) - b.book.map(PO.OFFSET[k])).groupby(K, as_index=False).lr.mean()
    x = pd.concat([pd.read_parquet(f) for s in SE for f in glob.glob(str(R / f"{files}_v2_{s}_*.parquet"))])
    m = pd.read_parquet(R / "master_prep.parquet", columns=K + [y], filters=[("season", "in", SE)])
    x = x[(x.started == 1) & (x.position != "GKP")]; starts = len(x); x = x.merge(m, on=K).merge(b, on=K); assert not x.duplicated(K).any()
    x["y"] = (x[y] > 0).astype(float); x["model"] = -np.expm1(-x[col]); x["odds"] = np.nan
    for s in SE:
        t = fit(x[x.season != s]); i = x.season == s; x.loc[i, "odds"] = -np.expm1(-np.exp(t[0] + t[1] * x.loc[i, "lr"]))
    return x, starts


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=str(ROOT / "data/forecasts/goal_bias.json")); o = ap.parse_args(); out = {"seasons": SE}
    for name, a in (("goals", ("g", "e_goals_start", "goals_scored", "goals")), ("assists", ("a", "e_assists_start", "assists", "assists"))):
        x, starts = market(*a); rng = np.random.default_rng(1); match = x.season + x.fixture.astype(str)
        for w in ("model", "odds"):
            p = x[w].clip(1e-4, .99); x["l_" + w] = -(x.y * np.log(p) + (1 - x.y) * np.log1p(-p))
        out[name] = {"n": len(x), "scorers": int(x.y.sum()), **{w: bias(x[w], x.y, match, EDGES if name == "goals" else EDGES[:-2] + [1], rng) for w in ("model", "odds")}}
        g = x.assign(d=x.l_model - x.l_odds).groupby(match).d.agg(["sum", "size"]).to_numpy(); i = rng.integers(0, len(g), (2000, len(g))); q = g[i, 0].sum(1) / g[i, 1].sum(1)
        print(f"== {name}: {starts} starts, {len(x)} priced; expected", x[["model", "odds", "y"]].sum().round(0).to_dict(), "log loss", {s: z[["l_model", "l_odds"]].mean().round(4).tolist() for s, z in x.groupby("season")},
              "model minus odds", round((x.l_model - x.l_odds).mean(), 4), np.percentile(q, [2.5, 97.5]).round(4).tolist())
        lr = lambda p: np.log(-np.log1p(-p)); z = x.assign(lr=lr(x.model.clip(1e-4, .99)))
        print("   slope of the model's chance (1 = right spread, below 1 = too spread out):", round(fit(z)[1], 3), {s: round(fit(q)[1], 3) for s, q in z.groupby("season")}, {s: round(fit(q)[1], 3) for s, q in z.groupby("position")})
        for w in ("model", "odds"):
            print("  ", w, *[f"\n     {r['lo']:.3f}-{r['hi']:.3f} n {r['n']:5d} p {r['p']:.3f} ratio {r['ratio']:.2f} {r['ci']}" for r in out[name][w]])
        for s, z in x.groupby("season"):
            if name == "assists":
                print("  ", s, "model", [(r["lo"], r["n"], r["ratio"], r["ci"]) for r in bias(z.model, z.y, z.fixture, [0, .05, .1, .15, .2, 1], rng)])
    Path(o.out).write_text(json.dumps(out, separators=(",", ":")), encoding="utf8")


if __name__ == "__main__":
    main()
