#!/usr/bin/env python3
"""Generate a small SYNTHETIC forecast that satisfies contracts/forecast.schema.json.

It is not model output: teams, players and numbers are invented (deterministic, stdlib only). Its purpose is to let the
website (and anyone without the private data) build, develop and test against the contract. The committed copy lives in
xfpl-web/fixtures/sample/forecast.json; regenerate it when the schema changes:

    python contracts/make_sample.py ../xfpl-web/fixtures/sample/forecast.json
    python contracts/validate_forecast.py ../xfpl-web/fixtures/sample/forecast.json
"""
import json
import math
import random
import sys
from pathlib import Path

SEED = 4
GWS = [12, 13, 14]
TEAMS = ["Alder", "Birch", "Cedar", "Dunmore", "Elm", "Fenwick", "Grove", "Hollin"]
SHORT = ["ALD", "BIR", "CED", "DUN", "ELM", "FEN", "GRO", "HOL"]
SHAPE = {"GKP": 1, "DEF": 4, "MID": 4, "FWD": 3}
BASE = {"GKP": 3.6, "DEF": 3.4, "MID": 3.9, "FWD": 4.2}      # mean xP given a start, before team / noise
PRICE = {"GKP": 4.5, "DEF": 4.5, "MID": 5.5, "FWD": 6.5}
NAMES = ["Ash", "Bell", "Cole", "Dale", "Eden", "Finch", "Gale", "Hart", "Ives", "Jarvis", "Kemp", "Lowe"]


def pmf_from_xp(xp, lo=-1, hi=24):
    """Score = 1 + 2K with K ~ Poisson((xp - 1) / 2): a plausible right-skewed distribution with mean ~ xp."""
    lam = max((xp - 1) / 2, 0.05)
    p = [0.0] * (hi - lo + 1)
    for k in range(0, 13):
        s = 1 + 2 * k
        if lo <= s <= hi:
            p[s - lo] += math.exp(-lam) * lam ** k / math.factorial(k)
    t = sum(p)
    return [x / t for x in p]


def trim(p, lo):
    nz = [i for i, x in enumerate(p) if x >= 0.0005]
    a, b = nz[0], nz[-1]
    q = [round(x, 4) for x in p[a:b + 1]]
    q[q.index(max(q))] = round(q[q.index(max(q))] + 1 - sum(q), 4)
    return {"lo": lo + a, "p": q}


def stats(p, lo):
    mean = sum((lo + i) * x for i, x in enumerate(p))
    cdf, qs = 0.0, {}
    for i, x in enumerate(p):
        cdf += x
        for q in (10, 50, 90):
            qs.setdefault(q, lo + i) if cdf >= q / 100 - 1e-9 else None
    p5 = sum(x for i, x in enumerate(p) if lo + i >= 5)
    p10 = sum(x for i, x in enumerate(p) if lo + i >= 10)
    return mean, qs, p5, p10


def main(out_path):
    rnd = random.Random(SEED)
    strength = {i + 1: rnd.uniform(-0.5, 0.5) for i in range(len(TEAMS))}
    teams = [{"id": i + 1, "name": n, "short": s} for i, (n, s) in enumerate(zip(TEAMS, SHORT))]
    fixtures, opp = [], {}
    for gi, gw in enumerate(GWS):
        order = list(range(1, len(TEAMS) + 1))
        order = order[gi:] + order[:gi]                      # rotate so opponents differ by gameweek
        for k in range(len(order) // 2):
            h, a = order[k], order[-1 - k]
            fid = 100 + gi * 10 + k
            ko = f"2026-12-{12 + gi * 7:02d}T{14 + k % 3}:00Z"
            xg_h, xg_a = round(1.4 + strength[h] - strength[a] * 0.6, 3), round(1.1 + strength[a] - strength[h] * 0.6, 3)
            fixtures.append({"id": fid, "gw": gw, "home": h, "away": a, "kickoff": ko, "xg_home": max(xg_h, 0.2), "xg_away": max(xg_a, 0.2)})
            opp[(fid, h)], opp[(fid, a)] = a, h
    players, pid = [], 1
    for t in teams:
        for pos, n in SHAPE.items():
            for j in range(n):
                name = f"{NAMES[(pid * 5) % len(NAMES)]}{pid}"
                mu = BASE[pos] + rnd.uniform(-1.3, 1.6) + (strength[t["id"]] if pos != "GKP" else 0)
                flag = rnd.random()
                status, chance, news = "a", None, ""
                if flag > 0.93:
                    status, chance, news = "d", 50, "Knock - 50% chance of playing"
                elif flag > 0.89:
                    status, chance, news = "i", 0, "Hamstring injury - expected back in January"
                ps = 0.9 if status == "a" else (0.4 if status == "d" else 0.0)
                pb = round(0.07 if status == "a" else 0.15 if status == "d" else 0.0, 3)
                fx = []
                for f in sorted((f for f in fixtures if t["id"] in (f["home"], f["away"])), key=lambda f: f["gw"]):
                    home = f["home"] == t["id"]
                    xp = round(max(mu + (0.25 if home else -0.1) + rnd.uniform(-0.4, 0.4), 1.2), 3)
                    lo = -1
                    p = pmf_from_xp(xp)
                    m, qs, p5, p10 = stats(p, lo)
                    xps = round(max(xp * 0.32, 0.4), 3)
                    ps_ = pmf_from_xp(xps)
                    pn = round(1 - ps - pb, 6)
                    pf = [ps * a + pb * b for a, b in zip(p, ps_)]
                    pf[lo * -1 + 0] += pn                      # no appearance scores 0 points
                    mf, qf, p5f, p10f = stats(pf, lo)
                    g = round(min(0.02 + (xp - 2) * 0.05, 0.7), 3) if pos in ("MID", "FWD") else 0.02
                    fx.append({
                        "gw": f["gw"], "h": GWS.index(f["gw"]) + 1, "fixture": f["id"], "opp": opp[(f["id"], t["id"])], "home": home,
                        "kickoff": f["kickoff"], "xi": status == "a", "xp": round(m, 3), "q10": float(qs[10]), "q50": float(qs[50]),
                        "q90": float(qs[90]), "p5": round(p5, 3), "p10": round(p10, 3), "var_ale": round(4 + xp, 3), "sd_epi": 0.4,
                        "parts": {"app": 1.95, "goals": g, "assists": round(g * 0.7, 3), "cs": 0.3 if pos in ("GKP", "DEF") else 0.1,
                                  "gc_pts": -0.4 if pos in ("GKP", "DEF") else 0.0, "saves_pts": 0.9 if pos == "GKP" else 0.0,
                                  "bonus": 0.5, "dc": 0.2 if pos == "DEF" else 0.1, "yellow": 0.12, "red": 0.01, "og": 0.0,
                                  "pen_miss": 0.0, "pen_saved": 0.01 if pos == "GKP" else 0.0},
                        "pmf": trim(p, lo),
                        "probs": {"g": g, "g2": round(g * g, 3), "a": round(g * 0.8, 3), "cs": 0.3, "dc": 0.2, "b": 0.45, "b3": 0.04,
                                  "sv": 0.5 if pos == "GKP" else 0.0, "yc": 0.12},
                        "probs_sub": {"g": round(g * 0.4, 3), "a": round(g * 0.3, 3), "cs": 0.08, "dc": 0.05, "b": 0.12, "sv": 0.0, "yc": 0.06},
                        "p_start": round(ps, 3), "p_sub": pb, "xp_sub": xps,
                        "full": {"xp": round(mf, 3), "q10": qf[10], "q50": qf[50], "q90": qf[90], "p5": round(p5f, 3),
                                 "p10": round(p10f, 3), "pmf": trim(pf, lo)}})
                players.append({"id": pid, "code": 900000 + pid, "name": name, "full_name": f"Sample {name}", "team": t["id"], "pos": pos,
                                "price": round(PRICE[pos] + max(mu - BASE[pos], 0) * 1.1, 1), "own": round(rnd.uniform(0.3, 35), 1),
                                "status": status, "chance_next": chance, "news": news, "fixtures": fx})
                pid += 1
    doc = {"schema_version": 4, "target": "SYNTHETIC SAMPLE DATA, not model output: expected FPL points GIVEN THAT THE PLAYER STARTS",
           "full_target": "SYNTHETIC SAMPLE: p_start x xp + p_sub x xp_sub", "season": "2026-27", "deadline_gw": GWS[0],
           "deadline_utc": "2026-12-12T11:00Z", "gameweeks": GWS, "snapshot_utc": "sample", "generated_utc": "2026-12-06T00:00:00Z",
           "model": {"tag": "SAMPLE", "season": "2026-27", "code_commit": "sample", "train_hash": "sample", "created_utc": "2026-12-06T00:00:00Z"},
           "intervals": "synthetic sample; not for analysis",
           "gates": [{"name": "G0 synthetic sample", "pass": True, "detail": "generated by contracts/make_sample.py"}],
           "teams": teams, "fixtures": fixtures, "players": players}
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps(doc, separators=(",", ":")))
    print(f"wrote {out_path} ({len(players)} players, {len(fixtures)} fixtures)")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "sample_forecast.json")
