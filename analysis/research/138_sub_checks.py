"""RESEARCH. Checks of the sub-model results: corner gain among corner-dependent players; defcon placebo, gain by group, leak test, change in points (docs/SUBMODELS_RESULTS.md)."""
import sys, warnings; from pathlib import Path; sys.path.insert(0, str(Path(__file__).parent)); warnings.filterwarnings("ignore")
import importlib, lib_player as L, numpy as np, pandas as pd
G, D = importlib.import_module("134_sub_goals"), importlib.import_module("135_sub_defcon")
r = pd.read_parquet(L.R/"sub_goals_dev.parquet"); K = ["season", "fixture", "element"]
h = pd.read_parquet(L.R/"sub_player.parquet"); h["own"] = h.h_x_cor/(h[["h_x_cor", "h_x_sp", "h_x_dfk", "h_x_op"]].sum(axis=1)+.5); h["ast"] = h.h_a_x_cor/(h[["h_a_x_cor", "h_a_x_sp", "h_a_x_op"]].sum(axis=1)+.5)
print("corner-dependent players: gain (nats) of the interaction, and observed/predicted by forecast corner volume")
for c, col in (("goal_open", "own"), ("assist", "ast")):
    x = r[r.comp == c].merge(h[K+[col]], on=K); q = x.groupby("season")[col].transform(lambda s: s.quantile(.9)); x = x[x[col] >= q]; b = x[x.m == "base"].set_index(K)
    for m in ("interaction, forecast corners", "interaction, forecast cor_xg", "CEILING interaction, actual corners", "CEILING interaction, actual cor_xg"):
        y = x[x.m == m].set_index(K); print(f"  {c:9s} top 10% share, {m:38s} n {len(y)} gain {(y.ll-b.ll.loc[y.index]).sum():+.2f}")
    t = pd.read_parquet(L.R/"sub_team_pred.parquet"); t = t[t.fixture.notna()]; w = pd.read_parquet(L.R/"apps.parquet", columns=K+["was_home"]); b = b.reset_index().merge(w, on=K); b["was_home"] = b.was_home.astype(bool); t["was_home"] = t.home == 1
    b = b.merge(t[["season", "fixture", "was_home", "corners_r400", "cor_xg_r400"]], on=["season", "fixture", "was_home"])
    for f in ("corners_r400", "cor_xg_r400"): z = b.groupby(pd.qcut(b[f], 3, labels=["low", "mid", "high"])); print("     obs/pred by", f, (z.y.sum()/z.p.sum()).round(3).to_dict(), "goals/assists", int(b.y.sum()))
print("\ndefcon, gain by group")
for mode in ("dev", "conf"):
    x = pd.read_parquet(L.R/f"sub_defcon_{mode}.parquet"); x = x.set_index(K+["m"]); A, B = (x.xs(m, level="m") for m in ("volume + seen by pos", "base")); B = B.loc[A.index]; d = A.ll-B.ll
    print(mode, "by position", d.groupby(A.position).agg(["sum", "mean", "size"]).round(4).to_dict("index")); s = (A.p-B.p); print("  size of change in P(hit): sd %.3f, 5-95%% %.3f to %.3f; share above 5 points %.2f" % (s.std(), *s.quantile([.05, .95]), (s.abs() > .05).mean()))
    print("  when the new model says higher / lower by 5+ points: old, new, actual", [[round(v, 3) for v in (B.p[k].mean(), A.p[k].mean(), A.hit[k].mean())]+[int(k.sum())] for k in (s > .05, s < -.05)])
print("\npoints: starters, pre-match minutes; seasons before 2025-26 re-scored as if defcon points (2) had existed")
Z = []
for se in L.DEV[1:]+["2025-26"]:
    x = pd.read_parquet(L.R/f"sub_defcon_{'conf' if se == '2025-26' else 'dev'}.parquet"); x = x[x.season == se].set_index(K+["m"]); A, B = (x.xs(m, level="m") for m in ("volume + seen by pos", "base")); B = B.loc[A.index]
    o = pd.read_parquet(L.R/f"part_v2_odds_{se}.parquet").set_index(K).loc[A.index]; live = se == "2025-26"
    Z.append(pd.DataFrame({"round": o["round"], "position": o.position, "total_points": o.total_points+(0 if live else 2*A.hit), "old": o.xp-(2*o.e_dc if live else 0)+2*B.pu, "new": o.xp-(2*o.e_dc if live else 0)+2*A.pu, "hit": A.hit, "po": B.pu, "pn": A.pu}).reset_index())
Z = pd.concat(Z, ignore_index=True); Z["d"] = 2*(Z.pn-Z.po)
for nm, z in (("2020-21..2024-25", Z[Z.season < "2025-26"]), ("2025-26", Z[Z.season == "2025-26"])):
    print(nm, "n", len(z)); print(pd.DataFrame({k: L.metrics(z, k) for k in ("old", "new")}).T.round(4).to_string())
    for g, q in (("all", z), ("DEF", z[z.position == "DEF"]), ("MID", z[z.position == "MID"])): print("  %s: points MSE %+.4f (%+.4f to %+.4f)" % (g, *L.boot(q, "new", "old")), "| defcon points alone %+.4f (%+.4f to %+.4f)" % L.boot(q.assign(h=2*q.hit, a=2*q.pn, b=2*q.po), "a", "b", "h"), "| expected if calibrated %+.4f" % -(q.d**2).mean())
    print("  seasons", (((z.new-z.total_points)**2-(z.old-z.total_points)**2).groupby(z.season).mean()).round(4).to_dict())
    e = z.assign(rest=(z.total_points-2*z.hit)-(z.new-2*z.pn)); u = e[e.position == "DEF"]; b_ = np.polyfit(u.d, u.rest, 1)[0]; print("  defenders: slope of the NON-defcon error on the change: %.2f (se %.2f); 0 = no interaction" % (b_, u.rest.std()/u.d.std()/len(u)**.5))
print("\nleak test: corrupt every match from 2023-24 GW20 on; forecasts for deadlines up to GW20 must not move")
T = importlib.import_module("lib_team"); m = pd.read_parquet(L.R/"sub_team.parquet"); a, b = m.home_cbi.to_numpy(float).copy(), m.away_cbi.to_numpy(float).copy(); bad = np.isnan(a) | np.isnan(b); a[bad] = b[bad] = np.nan; dl = m.deadline[(m.season == "2023-24") & (m["round"] == 20)].min(); kw = dict(hl=200, tau_a=.25, tau_d=.25, break_f=.8, prom=(0., 0.), k_obs=5., h0=.1)
f = lambda p, q: T.fit_predict(m, p/25, q/25, **kw); o = f(a, b); k = (m.t >= dl).to_numpy(); a[k], b[k] = a[k]*1.5, b[k]*.6; n = f(a, b); e = (m.deadline <= dl).to_numpy(); print("  rows compared", int((e & ~np.isnan(o[:, 0])).sum()), int((~e & ~np.isnan(o[:, 0])).sum())); print("  max change before/at the deadline", np.nanmax(np.abs(o[e]-n[e])), "| after (must move)", np.nanmax(np.abs(o[~e]-n[~e])).round(3))
me = importlib.import_module("137_sub_explore"); print("\nbonus ranking 2025-26 (exploratory)", {k: v if isinstance(v, str) else round(v, 1) for k, v in me.bonus("2025-26").items()})
print("\ndefcon: this match's forecast against another match's forecast for the same team (nats, 95% match bootstrap)")
for mode in ("dev", "conf"):
    x = pd.read_parquet(L.R/f"sub_defcon_{mode}.parquet").set_index(K+["m"]).ll; q = (x.xs("volume + seen by pos", level="m")-x.xs("PLACEBO another match's forecast", level="m")).groupby(["season", "fixture"]).sum().to_numpy()
    z = q[np.random.default_rng(0).integers(0, len(q), (2000, len(q)))].sum(1); print("  %s %+.1f (%+.1f to %+.1f)" % (mode, q.sum(), *np.percentile(z, [2.5, 97.5])))
