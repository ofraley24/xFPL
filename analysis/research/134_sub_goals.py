"""RESEARCH. Do corner forecasts improve the goal and assist models? Ceilings (actual corners) and candidates G1/G2/A1/A2 (docs/SUBMODELS_PLAN.md).
Usage: 134_sub_goals.py [2025-26]. Out-of-sample log-likelihood gain in nats, outfield starters, over v2's GLMs with the match's own odds."""
import os, sys, warnings; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent)); warnings.filterwarnings("ignore")
import lib_player as L, numpy as np, pandas as pd
from joblib import Parallel, delayed; from scipy.special import gammaln
V = L.mod("v2", "analysis/48_xp_model_v2.py")
TM = ["corners", "cor_xg", "cor_shots"]

def load(ts):
    d = pd.read_parquet(L.R/"apps.parquet", filters=[("season", "<=", ts)]).reset_index(drop=True)
    o = pd.read_parquet(L.R/"extra.parquet", columns=L.KEY+["odds_f", "odds_a"]); d = d.merge(o, on=L.KEY, how="left")
    if not os.environ.get("NOODDS"): d["lam_f"], d["lam_a"] = d.odds_f.fillna(d.lam_f), d.odds_a.fillna(d.lam_a)      # NOODDS: rates from past matches only, as for gameweeks 2-8
    d = V.set_team_rates(d, True)
    t = pd.read_parquet(L.R/"sub_team_pred.parquet"); t = t[t.fixture.notna()]; t["was_home"] = t.home == 1
    d["was_home"] = d.was_home.astype(bool)
    d = d.merge(t[["season", "fixture", "was_home"]+[f"{k}{s}" for k in TM for s in ("_y", "_r400")]], on=["season", "fixture", "was_home"], how="left")
    d = d.merge(pd.read_parquet(L.R/"sub_player.parquet"), on=L.KEY, how="left")
    return d

def design(ts):
    d = load(ts); tr = d.season < ts
    d = d.assign(sub=1.-d.started, sub_lm=(1.-d.started)*np.log(d.e))
    pri = V.priors(d[tr]); km = V.X13.estimate_k_full(pd.read_parquet(L.R/"split_half.parquet"), int(ts[:4])-1); F, _ = V.features(d, pri, km)
    A = pd.concat([d, F], axis=1); A = A.loc[:, ~A.columns.duplicated()]
    def sh(n, q, k):                                            # shrunk share, log
        n, q = A[n].fillna(0), A[q].fillna(0); p = n[tr].groupby(A.position[tr]).sum()/q[tr].groupby(A.position[tr]).sum().clip(lower=1e-9)
        return np.log(np.clip((n+A.position.map(p).astype(float)*k)/(q+k), 1e-5, None))
    N = {"s_cor": sh("h_x_cor", "h_t_x_cor", 2.), "s_corn": sh("h_n_cor", "h_t_n_cor", 20.), "s_acor": sh("h_a_x_cor", "h_t_x_cor", 2.)}
    A["h_np"] = A[["h_x_cor", "h_x_sp", "h_x_dfk", "h_x_op"]].sum(axis=1); A["h_xa"] = A[["h_a_x_cor", "h_a_x_sp", "h_a_x_op"]].sum(axis=1)
    c = np.exp(sh("h_x_cor", "h_np", 2.)); ca = np.exp(sh("h_a_x_cor", "h_xa", 1.5))
    for k in TM:
        f, y = np.log(A[k+"_r400"]), np.log(A[k+"_y"]+{"corners": .5, "cor_xg": .02, "cor_shots": .25}[k])
        N["f_"+k], N["o_"+k] = f, y
        for w, v in (("f", f), ("o", y)):
            R = np.exp((v-v[tr].mean())-(A.log_lamf-A.log_lamf[tr].mean())); N[f"m{w}_{k}"], N[f"ma{w}_{k}"] = np.log(1-c+c*R), np.log(1-ca+ca*R)
    N["cshare"], N["cashare"] = np.log(c), np.log(ca)
    return pd.concat([A, pd.DataFrame(N)], axis=1), tr

def pred(fit, te):
    return np.exp(te.assign(const=1., log_minutes=np.log(te.e))[fit["names"]].to_numpy(float)@fit["beta"])*te.e.to_numpy()

def one(ts):
    A, tr = design(ts); te = A[(A.season == ts) & (A.started == 1) & (A.position != "GKP")]; S = V.specs(V.Cfg()); out = []
    A["g_oth"] = (A.tgt_np_goals-A.y_g_cor).clip(lower=0); A["a_oth"] = (A.assists-A.y_a_cor).clip(lower=0); A["a_cor"] = np.minimum(A.y_a_cor, A.assists)
    for comp, y, cy, oy, sc, msh, rs in (("goal_open", "tgt_np_goals", "y_g_cor", "g_oth", ["s_cor", "s_corn"], "m", "cshare"), ("assist", "assists", "a_cor", "a_oth", ["s_acor"], "ma", "cashare")):
        s = S[comp]; Y = te[y].to_numpy(float); T = A[tr & A[y].notna() & A[cy].notna()]
        fit = lambda add=(), yy=y, x=None: V.fit_glm(T, {**s, "y": yy, "x": (x or s["x"])+list(add)})
        base = pred(fit(), te); P = {"base": base}
        P["corner share only"] = pred(fit([rs]), te)
        oth = pred(fit(yy=oy), te); cx = [c for c in s["x"]]+sc
        P["split, no corner forecast"] = oth+pred(fit(yy=cy, x=cx), te)
        for k in TM:
            P[f"split + forecast {k}"] = oth+pred(fit(["f_"+k], yy=cy, x=cx), te)
            P[f"interaction, forecast {k}"] = pred(fit([f"{msh}f_{k}"]), te)
            P[f"team term, forecast {k}"] = pred(fit(["f_"+k]), te)
            P[f"CEILING split + actual {k}"] = oth+pred(fit(["o_"+k], yy=cy, x=cx), te)
            P[f"CEILING interaction, actual {k}"] = pred(fit([f"{msh}o_{k}"]), te)
        for n, p in P.items(): out.append(pd.DataFrame({"comp": comp, "m": n, "season": ts, "fixture": te.fixture.to_numpy(), "element": te.element.to_numpy(), "p": p, "y": Y, "ll": Y*np.log(p)-p}))
        b = fit([f"{msh}f_cor_xg"]); i = b["names"].index(f"{msh}f_cor_xg"); print(ts, comp, "interaction coef (1 = mechanism fully real): %.2f se %.2f" % (b["beta"][i], b["cov"][i, i]**.5), flush=True)
        cc = np.exp(te.cshare if comp == "goal_open" else te.cashare); out[-1].attrs = {}
    return pd.concat(out)

def report(r, npar=1):
    b = r[r.m == "base"].set_index(["comp", "season", "fixture", "element"]).ll; rows = []; rg = np.random.default_rng(0)
    for (c, n), g in r.groupby(["comp", "m"], sort=False):
        x = g.set_index(["comp", "season", "fixture", "element"]); d = x.ll-b.loc[x.index]; q = d.groupby(["season", "fixture"]).sum(); se = q.groupby("season").sum()
        z = q.to_numpy()[rg.integers(0, len(q), (2000, len(q)))].sum(1); rows.append((c, n, d.sum(), *np.percentile(z, [2.5, 97.5]), (se > 0).sum(), *se.round(1), x.y.sum()/x.p.sum()))
    return pd.DataFrame(rows, columns=["comp", "model", "gain", "lo", "hi", "seasons+", *sorted(r.season.unique()), "obs/pred"])

if __name__ == "__main__":
    import importlib; me = importlib.import_module(Path(__file__).stem)      # workers import this file by name (set PYTHONPATH to this folder)
    SE = sys.argv[1:] or L.DEV
    r = pd.concat(Parallel(6)(delayed(me.one)(t) for t in SE)); r.to_parquet(L.R/f"sub_goals_{'dev' if len(SE) > 1 else SE[0]}{'_noodds' if os.environ.get('NOODDS') else ''}.parquet")
    pd.set_option("display.width", 220); pd.set_option("display.max_colwidth", 60); print(report(r).round(3).to_string(index=False))
