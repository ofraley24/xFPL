#!/usr/bin/env python3
"""Model v4 inputs and models in the pinned environment: the squad network and the trees of 55_fit_v4.py in plain numpy, the network's inputs
rebuilt from the live sources, and flag / transfer / injury-history features (analysis/research/92, whose functions are used as they are).

    python analysis/56_squad_v4.py base      # once: line-up history of Premier League clubs to 2026-06-30 -> data/models_v4/net_*.parquet
    python analysis/56_squad_v4.py check net|inputs|last|24   # numpy against the research outputs; 2025-26 rebuilt from the live sources
"""
import importlib.util
import json
import lzma
import re
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import erf

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT, V3, RES, TM = DATA / "models_v4", DATA / "models_v3", DATA / "research", DATA / "raw" / "transfermarkt_datasets"
KEY = ["season", "fixture", "element"]
K, C = 16, 36
PO = {"Goalkeeper": 1, "Centre-Back": 2, "Left-Back": 3, "Right-Back": 4, "Defensive Midfield": 5, "Central Midfield": 6, "Attacking Midfield": 7, "Left Midfield": 8,
      "Right Midfield": 9, "Left Winger": 8, "Right Winger": 9, "Second Striker": 10, "Centre-Forward": 10}
FALLBACK = {"GKP": 1, "DEF": 2, "MID": 6, "FWD": 10}
CT = {"GB1": 0, "FAC": 1, "CGB": 1, "CL": 2, "EL": 2, "UCOL": 2}


def load_mod(name, path):
    sp = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


# ------------------------------------------------------------------ models in numpy
def softmax(z):
    z = np.exp(z - z.max(-1, keepdims=True))
    return z / z.sum(-1, keepdims=True)


def net_predict(W, x, t, st, g, news=None):
    """research/96 (news None) and research/100: P(none, start, sub) for every candidate."""
    lin = lambda n, v: v @ W[n + ".weight"].T + W[n + ".bias"]
    gelu = lambda v: v * .5 * (1 + erf(v / np.sqrt(2)))
    def norm(n, v):
        m = v.mean(-1, keepdims=True)
        return (v - m) / np.sqrt(((v - m) ** 2).mean(-1, keepdims=True) + 1e-5) * W[n + ".weight"] + W[n + ".bias"]
    x, t, st, g = (np.asarray(v, float) for v in (x, t, st, g))
    B = len(x)
    ct = W["ct.weight"]
    tm = np.concatenate([t[..., :1] / 4, ct[t[..., 1].astype(int)], t[..., 2:3]], -1)[:, None].repeat(C, 1)
    h = gelu(lin("step", np.concatenate([x[..., :1], x[..., 1:] / 90, tm], -1))).reshape(B, C, -1)
    h = np.concatenate([h, st[..., :4], W["pos.weight"][st[..., 4].astype(int)]] + ([] if news is None else [news]), -1)
    h = lin("h.2", gelu(lin("h.0", h)))
    c = np.concatenate([g[:, [1]], g[:, [2]] / 10, g[:, [4]] / 10, g[:, [6]] / 5, g[:, [7]] / 4, g[:, [8]], ct[g[:, 0].astype(int)], ct[g[:, 3].astype(int)], ct[g[:, 5].astype(int)]], -1)
    h = h + lin("g.2", gelu(lin("g.0", c)))[:, None]
    mask = (x.sum((-1, -2)) == 0)[:, None, None, :]
    d, H = h.shape[-1], 4
    for a in ("at.0", "at.1"):
        q = norm(a + ".norm1", h) @ W[a + ".self_attn.in_proj_weight"].T + W[a + ".self_attn.in_proj_bias"]
        q, k, v = (z.reshape(B, C, H, d // H).transpose(0, 2, 1, 3) for z in np.split(q, 3, -1))
        s = softmax(np.where(mask, -1e30, q @ k.transpose(0, 1, 3, 2) / np.sqrt(d // H)))
        h = h + lin(a + ".self_attn.out_proj", (s @ v).transpose(0, 2, 1, 3).reshape(B, C, d))
        h = h + lin(a + ".linear2", gelu(lin(a + ".linear1", norm(a + ".norm2", h))))
    return softmax(lin("o.3", gelu(lin("o.1", norm("o.0", h)))))


def news_channel(k):
    """k: chance of playing per candidate, -1 = unknown."""
    return np.stack([k >= 0, np.where(k >= 0, 1 - k, 0), k == 0], -1).astype(float)


def tree_predict(T, X):
    """Mean probability of the LightGBM models packed by 55_fit_v4.py."""
    X = np.asarray(X, "float32").astype(float)
    F = np.zeros((int(T["model"].max()) + 1, len(X), 3))
    r = np.arange(len(X))
    feat, thr, left, right, val, isnan, dl = (T[k] for k in ("feat", "thr", "left", "right", "val", "nan", "dleft"))
    for root, c, m in zip(T["roots"], T["cls"], T["model"]):
        i = np.full(len(X), root)
        while True:
            f = feat[i]
            if (f < 0).all():
                break
            v = X[r, np.maximum(f, 0)]
            na = np.isnan(v)
            go = np.where(na & isnan[i], dl[i], np.where(na, 0., v) <= thr[i])
            i = np.where(f < 0, i, np.where(go, left[i], right[i]))
        F[m, :, c] += val[i]
    return softmax(F).mean(0)


def load_npz(name):
    z = np.load(OUT / f"{name}.npz")
    return {k: z[k] for k in z.files}


# ------------------------------------------------------------------ the network's inputs (research/95, one club match at a time)
def base():
    """As the first lines of research/95, for the clubs that were ever in the Premier League data."""
    OUT.mkdir(parents=True, exist_ok=True)
    clubs = set(pd.read_parquet(V3 / "squad_clubs.parquet").club)
    g = pd.read_csv(TM / "games.csv.gz", usecols=["game_id", "competition_id", "season", "date", "home_club_id", "away_club_id", "competition_type"], parse_dates=["date"])
    g = g[(g.date < "2026-07-01") & ~g.competition_type.eq("national_team_competition")]
    g["ct"] = np.select([g.competition_type == "domestic_league", g.competition_type == "domestic_cup", g.competition_id.isin(["CL", "EL", "UCOL"])], [0, 1, 2], 3)
    q = pd.concat([g[["game_id", "date", "ct", "home_club_id"]].rename(columns={"home_club_id": "club"}).assign(h=1),
                   g[["game_id", "date", "ct", "away_club_id"]].rename(columns={"away_club_id": "club"}).assign(h=0)])
    q = q[q.club.isin(clubs)]
    l = pd.concat([x[x.club_id.isin(clubs)] for x in pd.read_csv(TM / "game_lineups.csv.gz", usecols=["game_id", "player_id", "club_id", "type", "position"], chunksize=500_000)])
    l = l.drop_duplicates(["game_id", "player_id"])
    a = pd.read_csv(TM / "appearances.csv.gz", usecols=["game_id", "player_id", "minutes_played"]).drop_duplicates(["game_id", "player_id"])
    l["st"] = l.type.eq("starting_lineup")
    l = l[l.game_id.isin(g.game_id)]
    n = l.groupby(["game_id", "club_id"]).st.sum()
    q["rec"] = pd.MultiIndex.from_frame(q[["game_id", "club"]]).isin(n[n == 11].index)
    l = l.merge(a, on=["game_id", "player_id"], how="left")
    l["mp"] = np.where(l.game_id.isin(set(a.game_id)), l.minutes_played.fillna(0), np.where(l.st, 80, 0))
    l = l[l.st | (l.mp > 0)]
    l["po"] = l.position.map(PO).fillna(0).astype(int)
    q.sort_values(["club", "date", "game_id"]).to_parquet(OUT / "net_games.parquet", index=False)
    l[["game_id", "player_id", "club_id", "st", "mp", "po"]].to_parquet(OUT / "net_apps.parquet", index=False)
    m = pd.read_parquet(RES / "master_prep.parquet", columns=KEY + ["code", "round", "kickoff_time", "started", "minutes"])
    m = m[m.season < "2026-27"].merge(pd.read_parquet(RES / "ff_last.parquet", columns=KEY + ["c_k"]), on=KEY, how="left", validate="1:1")
    m.to_parquet(OUT / "flag_history.parquet", index=False)             # starts and deadline flags of earlier seasons, for the injury history
    print(f"{len(q):,} club matches, {len(l):,} appearances; {len(m):,} player-fixtures with {int(m.c_k.notna().sum()):,} flags")


def day(x):
    return pd.to_datetime(x).to_numpy().astype("datetime64[D]").astype(int)


def match_inputs(q, z, targets, fallback=None):
    """q: one club's matches (game_id, date, ct, h, rec), sorted; z: its appearances; targets: {game_id: cut day}.
    Only recorded matches dated before the cut are read. fallback: player -> position code where the window shows none."""
    r = q[q.rec].reset_index(drop=True)
    z = z[z.game_id.isin(r.game_id)]
    pid, pi = np.unique(z.player_id, return_inverse=True)
    gi = z.game_id.map({x: i for i, x in enumerate(r.game_id)}).to_numpy()
    ST = np.zeros((len(pid), len(r)), "uint8")
    MP, PS = ST.copy(), ST.copy()
    ST[pi, gi], MP[pi, gi], PS[pi, gi] = z.st, np.minimum(z.mp, 120), z.po
    PL = (MP > 0) | (ST > 0)
    cs = np.c_[np.zeros(len(pid)), ST.cumsum(1)]
    rd, rc, ad, ac = day(r.date), r.ct.to_numpy(), day(q.date), q.ct.to_numpy()
    aid = {x: i for i, x in enumerate(q.game_id)}
    out = {}
    for gm, cut in targets.items():
        A = aid[gm]
        j = int((rd < cut).sum())
        if j < 8:
            continue
        a0 = max(0, j - K)
        cand = np.flatnonzero(PL[:, a0:j].any(1))
        if len(cand) > C:
            cand = cand[np.argsort(-MP[cand, a0:j].sum(1).astype(int))[:C]]
        n, w = len(cand), slice(K - (j - a0), K)
        x, t, s = np.zeros((C, K, 2), "uint8"), np.zeros((K, 3), "float32"), np.zeros((C, 5), "float32")
        x[:n, w, 0], x[:n, w, 1] = ST[cand, a0:j], MP[cand, a0:j]
        t[w, 0], t[w, 1], t[w, 2] = np.log1p(cut - rd[a0:j]), rc[a0:j], 1
        pr = np.flatnonzero(ad[:A] < cut)
        pr = pr[-1] if len(pr) else -1
        nx = A + 1
        g = [ac[A], q.h.iloc[A], min(ad[A] - ad[pr], 20) if pr >= 0 else 20, ac[pr] if pr >= 0 else 0, min(ad[nx] - ad[A], 20) if nx < len(ad) else 20, ac[nx] if nx < len(ad) else 0,
             ((ad < cut) & (ad >= cut - 21)).sum(), ((ad > ad[A]) & (ad <= ad[A] + 10)).sum(), (pd.Timestamp(q.date.iloc[A]).dayofyear - 182) % 365 / 365]
        f = PL[cand, :j]
        s[:n, 0], s[:n, 1] = (cs[cand, j] - cs[cand, max(0, j - 38)]) / 38, (cs[cand, j] - cs[cand, max(0, j - 100)]) / 100
        s[:n, 2], s[:n, 3] = np.log1p(j - 1 - (j - 1 - f[:, ::-1].argmax(1))), np.log1p(j - f.argmax(1))
        for i, (p, v) in enumerate(zip(pid[cand], PS[cand, a0:j])):
            s[i, 4] = np.bincount(v[v > 0], minlength=11).argmax() if (v > 0).any() else (fallback or {}).get(p, 0)
        ids = np.zeros(C, "int64")
        ids[:n] = pid[cand]
        out[gm] = (x, t, s, np.array(g, "float32"), ids)
    return out


def positions(apps, players, extra):
    """Player -> position code: most frequent of his last 16 recorded ones, else the dataset's listed one, else the FPL position (extra)."""
    p = apps[apps.po > 0].groupby("player_id").tail(16).groupby("player_id").po.agg(lambda v: np.bincount(v).argmax()).to_dict()
    listed = players.set_index("player_id").sub_position.map(PO).dropna().astype(int).to_dict()
    return {**extra, **listed, **p}


def run_net(W, I, k_of=None):
    """I: {(game, club): inputs}. k_of(game, club, ids) -> chance of playing (nan = no flag known); None for the network without news."""
    keys = list(I)
    x, t, s, g, ids = (np.stack([I[k][j] for k in keys]) for j in range(5))
    nw = None
    if k_of is not None:
        k = np.full(ids.shape, -1.)
        for i, (gm, cl) in enumerate(keys):
            v = k_of(gm, cl, ids[i])
            if np.isfinite(v).sum() >= 8:
                k[i] = np.where(np.isfinite(v), v, 1.)
        nw = news_channel(k)
    P = net_predict(W, x, t, s, g, nw)
    r, c = np.nonzero(ids)
    return pd.DataFrame({"game_id": [keys[i][0] for i in r], "club": [keys[i][1] for i in r], "player_id": ids[r, c], "q_n": P[r, c, 0], "q_s": P[r, c, 1], "q_u": P[r, c, 2]})


def season_history(before, app, games, players, extra):
    """Dataset history up to `before` plus this season's appearances and matches from the live sources (51_squad_v3.assemble's layout)."""
    q, l = pd.read_parquet(OUT / "net_games.parquet"), pd.read_parquet(OUT / "net_apps.parquet")
    q = q[q.date < before]
    l = l[l.game_id.isin(q.game_id)].merge(q[["game_id", "date"]].drop_duplicates("game_id"), on="game_id").sort_values("date", kind="stable")
    fall = positions(l, players, extra)
    a = app.assign(st=app.st > 0, po=0)
    n = a.groupby(["game_id", "club_id"]).st.sum()
    x = pd.concat([games[["game_id", "date", "competition_id", s]].rename(columns={s: "club"}).assign(h=h) for s, h in (("home_club_id", 1), ("away_club_id", 0))]).dropna(subset=["club"])
    x["ct"] = x.competition_id.map(CT)
    x["rec"] = pd.MultiIndex.from_frame(x[["game_id", "club"]]).isin([i for i, v in n.items() if v >= 8])
    q = pd.concat([q, x.drop(columns="competition_id")], ignore_index=True)
    q["date"] = pd.to_datetime(q.date).dt.normalize()
    return q.sort_values(["club", "date", "game_id"], kind="stable"), pd.concat([l.drop(columns="date"), a[["game_id", "player_id", "club_id", "st", "mp", "po"]]], ignore_index=True), fall


def inputs_for(q, l, targets, fall):
    """targets: rows of game_id, club, cut (day number)."""
    out, L = {}, {k: v for k, v in l[l.club_id.isin(targets.club)].groupby("club_id")}
    for cl, x in targets.groupby("club"):
        if cl in L:
            for g, v in match_inputs(q[q.club == cl].reset_index(drop=True), L[cl], dict(zip(x.game_id, x.cut)), fall).items():
                out[(g, cl)] = v
    return out


# ------------------------------------------------------------------ flags, transfers, injury history
F92 = load_mod("ff92", "analysis/research/92_flag_features.py")
SNAP_COLS = ["id", "code", "status", "chance_of_playing_next_round", "news", "news_added", "transfers_in_event", "transfers_out_event", "selected_by_percent", "cost_change_event", "team"]


def snapshot_frame(boot, t):
    """The columns of research/91 for one FPL snapshot taken at t. No points are read."""
    nx = next(e for e in boot["events"] if e.get("is_next"))
    x = pd.DataFrame(boot["elements"]).reindex(columns=SNAP_COLS).rename(columns={"id": "element"})
    for c in ("selected_by_percent", "chance_of_playing_next_round"):
        x[c] = pd.to_numeric(x[c], errors="coerce").astype("float32")
    return x.assign(round=nx["id"], snap=t, deadline=pd.Timestamp(nx["deadline_time"]).tz_convert(None), total_players=boot.get("total_players"))


def snapshot_list(first):
    """(time, loader) of every stored snapshot of the season: our own, and the public archive (four a day) for the weeks before we collected."""
    L = []
    for p in (DATA / "raw" / "fpl_api").iterdir():
        if re.fullmatch(r"\d{8}T\d{6}Z", p.name) and (p / "bootstrap.json").exists():
            L.append((pd.Timestamp(datetime.strptime(p.name, "%Y%m%dT%H%M%SZ")), lambda p=p: json.loads((p / "bootstrap.json").read_text(encoding="utf-8"))))
    for f in (DATA / "raw" / "fplcache" / "repo" / "cache").glob(f"{first.year}/*/*/*.json.xz"):
        t = pd.Timestamp(f"{f.parts[-4]}-{int(f.parts[-3]):02d}-{int(f.parts[-2]):02d} {f.name[:2]}:{f.name[2:4]}")
        if t >= first:
            L.append((t, lambda f=f: json.loads(lzma.open(f).read())))
    return sorted(L, key=lambda x: x[0])


def past_flags(season, boot, rows, t):
    """c_k before each earlier deadline of the season, at the last snapshot 90 minutes or more before it (k_last) and the one nearest to 24 h (k_24).
    rows: the season's player-fixtures (round, element, fixture, kickoff_time). Kept in data/models_v4: an earlier week never changes."""
    f = OUT / f"flags_{season}.parquet"
    old = pd.read_parquet(f) if f.exists() else pd.DataFrame(columns=["round", "element", "fixture", "k_last", "k_24"])
    todo = [e for e in boot["events"] if e["id"] < t and e["id"] not in set(old["round"])]
    if not todo:
        return old
    L, new = snapshot_list(pd.Timestamp(boot["events"][0]["deadline_time"]).tz_convert(None) - pd.Timedelta(days=8)), []
    for e in todo:
        dl = pd.Timestamp(e["deadline_time"]).tz_convert(None)
        near = [(dl - s, s, g) for s, g in L if pd.Timedelta(minutes=90) <= dl - s <= pd.Timedelta(hours=96)]
        o = rows[rows["round"] == e["id"]][["round", "element", "fixture", "kickoff_time"]].reset_index(drop=True)
        for tag, pick in (("k_last", lambda x: x[0]), ("k_24", lambda x: abs(x[0] - pd.Timedelta(hours=24)))):
            o[tag] = np.nan
            if near:
                _, s, g = min(near, key=pick)
                x = snapshot_frame(g(), s)
                if x["round"].iloc[0] == e["id"]:
                    q = o[["element", "kickoff_time"]].merge(x, on="element", how="left")
                    h = q.snap.notna().to_numpy()
                    o.loc[h, tag] = F92.flags(q[h].reset_index(drop=True)).c_k.to_numpy()
        print(f"GW{e['id']} flags: last snapshot {min(near)[0] / pd.Timedelta(hours=1):.1f} h before the deadline" if near else f"GW{e['id']}: no snapshot in the 4 days before the deadline, flags missing")
        new.append(o.drop(columns="kickoff_time"))
    out = pd.concat([old] + new, ignore_index=True)
    out.to_parquet(f, index=False)
    return out


def flag_features(x, day_before):
    """c_ and x_ columns of research/92 for the rows of one deadline. x: KEY, was_home, position, kickoff_time and the snapshot columns;
    day_before: element, in1, out1 from the same window's snapshot about a day earlier (may be empty)."""
    x = x.reset_index(drop=True)
    F = F92.flags(x[x.snap.notna()]).reindex(x.index)          # a player missing from the snapshot has no flags
    x = x.merge(day_before, on="element", how="left")
    o, i, u = x.selected_by_percent / 100 * x.total_players, x.transfers_in_event, x.transfers_out_event
    F["x_sell"], F["x_buy"], F["x_net"] = np.log1p(u) - np.log(o + 2000), np.log1p(i) - np.log(o + 2000), (i - u) / (o + 20000)
    F["x_sell1"], F["x_net1"] = np.log1p((u - x.out1).clip(lower=0)) - np.log(o + 2000), ((i - x.in1) - (u - x.out1)) / (o + 20000)
    F["x_own"], F["x_price"] = np.log10(x.selected_by_percent + .05), x.cost_change_event
    g = [x.fixture, x.was_home]
    for c in ("x_sell", "x_net", "x_sell1", "x_own"):
        F[c + "_rk"] = F[c].groupby(g).rank(pct=True)
    F["x_ownshare"] = (10 ** F.x_own) / (10 ** F.x_own).groupby(g + [x.position]).transform("sum")
    return F


def team_features(d):
    """The derived columns of research/94 load(): d has KEY, was_home, position, fp, t_st5, c_k, h_fit8."""
    g = [d.season, d.fixture, d.was_home]
    k, pos = d.c_k.fillna(1.), d.fp.fillna(d.position)
    v = (d.t_st5.fillna(0) * (1 - k)).where(d.c_k.notna())
    r = g + [d.position]
    return pd.DataFrame({"v_pos": v.groupby(g + [pos]).transform("sum", min_count=1) - v, "v_team": v.groupby(g).transform("sum", min_count=1) - v,
                         "r_h8": d.h_fit8.groupby(r).rank(ascending=False), "r_avail": d.h_fit8.where(k > 0).groupby(r).rank(ascending=False),
                         "r_sum": (d.h_fit8.fillna(0) * k).groupby(r).transform("sum")})


def net_features(d, p):
    """research/99 data(): p is 'qa' or 'qb'; d also has p_s and p_u."""
    g = [d.season, d.fixture, d.was_home]
    k, pos = d.c_k.fillna(1.), d.fp.fillna(d.position)
    v = d[p + "_s"].fillna(0) * (1 - k)
    return pd.DataFrame({p + "_s": d[p + "_s"], p + "_u": d[p + "_u"], p + "_vac": v.groupby(g + [pos]).transform("sum") - v, p + "_rk": (d[p + "_s"] * k).groupby(g + [d.position]).rank(ascending=False)})


def solve(ps, pb, gk, g, n_sub, it=200):
    """research/99: per team one goalkeeper and ten outfield starts, n_sub substitute appearances. Returns P(none, start, sub)."""
    G = g.max() + 1
    c, b, pn, h = np.zeros(2 * G), np.zeros(G), np.maximum(1 - ps - pb, 1e-9), g * 2 + gk
    want = np.where(np.arange(2 * G) % 2 == 1, 1., 10.)
    for _ in range(it):
        es, eb = ps * np.exp(c[h]), pb * np.exp(b[g])
        z = pn + es + eb
        s, u = es / z, eb / z
        c += np.clip((want - np.bincount(h, s, 2 * G)) / np.maximum(np.bincount(h, s * (1 - s), 2 * G), .05), -1, 1) * .8
        b += np.clip((n_sub - np.bincount(g, u, G)) / np.maximum(np.bincount(g, u * (1 - u), G), .3), -1, 1) * .8
    return np.c_[1 - s - u, s, u]


def availability_inputs(d, x, day_before, season_rows, flags, tag, p):
    """Every v4 input except v2's own, for the rows of one deadline.
    d: KEY, code, round, was_home, position, kickoff_time, fp, t_ columns, p_s and p_u (p = qa or qb). x: snapshot_frame of the deadline.
    season_rows: the season's earlier player-fixtures (KEY, code, round, kickoff_time, started, minutes). flags: past_flags. tag: last or 24."""
    d = d.reset_index(drop=True)
    F = flag_features(d[KEY + ["was_home", "position", "kickoff_time"]].merge(x.drop(columns=["code", "round"]), on="element", how="left", validate="m:1"), day_before)
    old = pd.read_parquet(OUT / "flag_history.parquet")
    now = season_rows.merge(flags[["round", "element", "fixture", "k_last", "k_24"]], on=["round", "element", "fixture"], how="left")
    h = pd.concat([old[(old.season < d.season.iloc[0]) & old.code.isin(d.code)], now[now.code.isin(d.code)].assign(c_k=lambda q: q.k_last), d[KEY + ["code", "round", "kickoff_time"]].assign(started=0, minutes=0, c_k=F.c_k)], ignore_index=True)
    h["kickoff_time"] = pd.to_datetime(h.kickoff_time, utc=True)
    h = h.sort_values(["code", "kickoff_time", "fixture"]).reset_index(drop=True)
    H = d[KEY].merge(pd.concat([h[KEY], F92.history(h, h.c_k)], axis=1), on=KEY, validate="1:1").drop(columns=KEY)
    o = pd.concat([d, F, H], axis=1)
    pv = pd.concat([now.assign(k=now["k_" + tag]), o.assign(k=o.c_k)])[["code", "round", "kickoff_time", "fixture", "k"]]
    pv = pv.assign(kickoff_time=pd.to_datetime(pv.kickoff_time, utc=True)).sort_values(["code", "kickoff_time", "fixture"]).drop_duplicates(["code", "round"])
    for i in (1, 2):
        pv[f"p_k{i}"] = pv.groupby("code").k.shift(i)
    o = o.merge(pv[["code", "round", "p_k1", "p_k2"]], on=["code", "round"], how="left", validate="m:1")
    N = net_features(o, p)
    return pd.concat([o.drop(columns=[p + "_s", p + "_u"]), team_features(o), N], axis=1)


# ------------------------------------------------------------------ checks on 2025-26, models fitted without it
def log_loss(P, y):
    return -np.log(np.clip(P[np.arange(len(y)), y], 1e-6, 1))


def live_nets(season="2025-26", nets="AB"):
    """The networks' outputs for a finished season, with their inputs rebuilt from the live sources (51_squad_v3.rebuild's recipe)."""
    SQ = load_mod("sq51", "analysis/51_squad_v3.py")
    import core_insights as CI
    cut = pd.Timestamp(f"{season[:4]}-07-01")
    *_, players = SQ.load_base(cut)
    d = SQ.master_rows()
    d = d[d.season == season].reset_index(drop=True)
    d["player_id"] = d.code.map(pd.read_parquet(V3 / "squad_codes.parquet").set_index("code").player_id).fillna(d.code + SQ.SYN).astype("int64")
    tx = pd.read_csv(DATA / "crosswalk" / "team_crosswalk.csv")
    by_id = tx[tx.season == season].set_index("fpl_team_id").us_team.map(pd.read_parquet(V3 / "squad_clubs.parquet").set_index("team").club)
    sha = CI.git("rev-parse", "origin/HEAD").strip()
    T = CI.csv(sha, f"data/{season[:4]}-{int(season[:4]) + 1}/teams.csv").set_index("code").id
    app, cg = SQ.assemble(season, d.assign(opp=0), T.map(by_id).to_dict(), dict(zip(d.element, d.player_id)), sha)
    lg = d.drop_duplicates("fixture")[["fixture", "date", "home_club_id", "away_club_id"]]
    lg = lg.assign(game_id=-lg.fixture, competition_id="GB1").drop(columns="fixture")
    q, l, fall = season_history(cut, app, pd.concat([cg, lg], ignore_index=True), players, dict(zip(d.player_id, d.position.map(FALLBACK))))
    tg = d.drop_duplicates(["fixture", "club"])[["fixture", "club", "deadline", "date"]]
    tg = pd.DataFrame({"game_id": -tg.fixture, "club": tg.club, "cut": np.minimum(day(tg.deadline), day(tg.date))})
    I = inputs_for(q, l, tg, fall)
    fl = pd.read_parquet(RES / "ff_last.parquet", columns=KEY + ["c_k"]).merge(d[KEY + ["player_id"]], on=KEY).dropna()
    kd = dict(zip(zip(-fl.fixture, fl.player_id), fl.c_k))
    o = []
    for v in nets:
        p = run_net(load_npz(f"net_{v}_to2024-25"), I, (lambda g, c, ids: np.array([kd.get((g, i), np.nan) for i in ids])) if v == "B" else None)
        o.append(p.assign(fixture=-p.game_id).merge(d[["fixture", "player_id", "club", "element"]], on=["fixture", "player_id", "club"])
                 .rename(columns={"q_s": f"q{v.lower()}_s", "q_u": f"q{v.lower()}_u"})[["fixture", "element", f"q{v.lower()}_s", f"q{v.lower()}_u"]])
    return o[0]


ok = lambda name, good, detail="": print(("PASS " if good else "FAIL ") + name + "  " + detail, flush=True)


def check_net():
    # 1. tensors and network against research
    M, z = pd.read_parquet(RES / "squad_net_meta.parquet"), np.load(RES / "squad_net.npz")
    i = np.flatnonzero(((M.comp == "GB1") & (M.season == 2025)).to_numpy())
    A = {k: z[k][i] for k in "XTSGP"}
    q, l = pd.read_parquet(OUT / "net_games.parquet"), pd.read_parquet(OUT / "net_apps.parquet")
    fx = pd.read_parquet(RES / "tm_fixture_xw.parquet", columns=["season", "fixture", "game_id"])
    m = pd.read_parquet(RES / "master_prep.parquet", columns=["season", "fixture", "element", "code", "deadline"])
    dl = fx.merge(m.drop_duplicates(["season", "fixture"])[["season", "fixture", "deadline"]], on=["season", "fixture"]).set_index("game_id").deadline
    t = M.iloc[i][["game_id", "club", "day"]]
    t["cut"] = np.minimum(day(pd.to_datetime(t.game_id.map(dl), utc=True).dt.tz_localize(None)), t.day)
    I = inputs_for(q, l, t, {})
    B = [np.stack([I[(g, c)][j] for g, c in zip(t.game_id, t.club)]) for j in range(5)]
    ok("network inputs equal research/95", all(np.allclose(B[j], A[k]) for j, k in enumerate("XTSGP")), f"{len(i)} team matches")
    xw = pd.read_parquet(RES / "tm_player_xw.parquet", columns=["code", "player_id"]).drop_duplicates("player_id")
    fl = pd.read_parquet(RES / "ff_last.parquet", columns=KEY + ["c_k"]).dropna().merge(m, on=KEY).merge(fx, on=["season", "fixture"]).merge(xw, on="code")
    kd = dict(zip(zip(fl.game_id, fl.player_id), fl.c_k))
    for v, f in (("A", "sqn"), ("B", "sqnB")):
        p = run_net(load_npz(f"net_{v}_to2024-25"), I, (lambda g, c, ids: np.array([kd.get((g, x), np.nan) for x in ids])) if v == "B" else None)
        r = pd.read_parquet(RES / f"{f}_2025.parquet").merge(p, on=["game_id", "club", "player_id"], suffixes=("", "_n"))
        e = np.abs(r[["q_n", "q_s", "q_u"]].to_numpy() - r[["q_n_n", "q_s_n", "q_u_n"]].to_numpy()).max()
        ok(f"numpy network {v} equals PyTorch", e < 1e-4 and len(r) == len(p), f"max difference {e:.1e}, {len(r):,} players")


def check_inputs(season="2025-26"):
    """The live code for flags, transfers and injury history, run for three past deadlines, against the research features."""
    a = pd.read_parquet(RES / f"fplcache_{season}.parquet").drop(columns="season")
    a = a[a.deadline - a.snap >= pd.Timedelta(minutes=90)]
    m = pd.read_parquet(OUT / "flag_history.parquet")
    m = m[m.season == season]
    f24 = pd.read_parquet(RES / "ff_24.parquet", columns=KEY + ["c_k"]).rename(columns={"c_k": "k_24"})
    fl = m.rename(columns={"c_k": "k_last"}).merge(f24, on=KEY)
    for hz, p in (("last", "qb"), ("24", "qa")):
        D = pd.read_parquet(OUT / f"check_design_{hz}.parquet")
        cols = [c for c in D.columns[9:] if not c.startswith("b_")]
        d0 = pd.read_parquet(RES / "av_design.parquet", columns=KEY + ["fp", "kickoff_time"])
        D = D.merge(d0, on=KEY, validate="1:1")
        for t in (4, 17, 33):
            q, w = D[D["round"] == t].reset_index(drop=True), a[a["round"] == t]
            hb = (w.deadline - w.snap) / pd.Timedelta(hours=1)
            u = hb.drop_duplicates()
            h0 = u.iloc[(u - (0 if hz == "last" else 24)).abs().argmin()]
            h1 = u.iloc[(u - h0 - 24).abs().argmin()]
            y = w[hb == h1][["element", "transfers_in_event", "transfers_out_event"]].set_axis(["element", "in1", "out1"], axis=1)
            y = y if abs(h1 - h0 - 24) < 9 else y.iloc[:0]
            x = w[hb == h0].drop_duplicates("element")
            o = availability_inputs(q[KEY + ["code", "round", "was_home", "position", "kickoff_time", "fp"] + [c for c in cols if c[:2] == "t_"] + [p + "_s", p + "_u"]], x, y,
                                    m[m["round"] < t].drop(columns="c_k"), fl, hz, p)
            o = q[KEY].merge(o, on=KEY, validate="1:1")
            bad = [c for c in cols if not np.allclose(o[c].to_numpy(float), q[c].to_numpy(float), equal_nan=True, atol=1e-5)]
            ok(f"{hz}, GW{t}: live code gives the research inputs", not bad, f"{len(cols)} inputs, {len(q)} rows" + (f"; different: {bad}" if bad else ""))


def check_live(hz):
    """Trees and balance against research, then with squad and network inputs from the live sources."""
    N, sq = live_nets(nets="B" if hz == "last" else "A"), pd.read_parquet(V3 / "squad_rebuild_2025-26.parquet").drop(columns="round")
    for v in ["qb" if hz == "last" else "qa"]:
        d = pd.read_parquet(OUT / f"check_design_{hz}.parquet")
        cols, T = [c for c in d.columns[9:]], load_npz(f"avail_{hz}_to2024-25")
        ref = pd.read_parquet(RES / ("lab2_2025-26.parquet" if hz == "last" else "lab24_2025-26.parquet"))
        nm = "rec_netB" if hz == "last" else "rec_netA"
        ref = d[KEY].merge(ref, on=KEY, validate="1:1")[[f"{nm}_{j}" for j in "nsu"]].to_numpy()
        g, gk, k = pd.factorize(d.fixture.astype(str) + d.was_home.astype(str))[0], (d.position == "GKP").to_numpy().astype(int), (d.c_k.fillna(1) > 0).to_numpy().astype(float)
        n_sub = ref[:, 2].sum() / (g.max() + 1)
        P = tree_predict(T, d[cols])
        P = solve(P[:, 1] * k, P[:, 2] * k, gk, g, n_sub)
        ok(f"{hz}: numpy trees and balance equal research", np.abs(P - ref).max() < .02 and np.abs(P - ref).mean() < 1e-4, f"max difference {np.abs(P - ref).max():.1e}, mean {np.abs(P - ref).mean():.1e}")
        s = d[KEY].merge(sq, on=KEY, how="left", validate="1:1")
        e = d.copy()
        for c in (c for c in cols if c.startswith("t_")):
            e[c] = s[c].to_numpy(float)
        e["fp"] = s.fp.to_numpy()
        for c, x in team_features(e).items():
            e[c] = x.to_numpy()
        e = e.drop(columns=[c for c in cols if c.startswith(v + "_")]).merge(N[["fixture", "element", v + "_s", v + "_u"]], on=["fixture", "element"], how="left", validate="1:1")
        for c, x in net_features(e, v).items():
            e[c] = x.to_numpy()
        L = tree_predict(T, e[cols])
        L = solve(L[:, 1] * k, L[:, 2] * k, gk, g, n_sub)
        own, y = (d.own >= .01).to_numpy() & d.c_k.notna().to_numpy(), d.y.to_numpy(int)
        a = d[v + "_s"].notna() & e[v + "_s"].notna()
        print(f"{hz}: log loss, owned by 1% or more: research inputs {log_loss(P, y)[own].mean():.4f}, live inputs {log_loss(L, y)[own].mean():.4f}; network P(start) correlation {np.corrcoef(d[v + '_s'][a], e[v + '_s'][a])[0, 1]:.4f}, "
              f"players with network output {d[v + '_s'].notna().sum():,} -> {e[v + '_s'].notna().sum():,}")
        o = d[KEY].copy()
        for j, z_ in enumerate("nsu"):
            o["live_" + z_], o["res_" + z_] = L[:, j], P[:, j]
        o.to_parquet(OUT / f"check_live_{hz}.parquet", index=False)


if __name__ == "__main__":
    {"base": base, "check": lambda: {"net": check_net, "inputs": check_inputs}.get(sys.argv[2], lambda: check_live(sys.argv[2]))()}.get(sys.argv[1] if len(sys.argv) > 1 else "", lambda: print(__doc__))()
