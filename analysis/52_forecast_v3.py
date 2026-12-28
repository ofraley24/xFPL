#!/usr/bin/env python3
"""Model v3, for review: v2 plus three inputs for the NEXT gameweek. Writes only to data/forecasts_v3, never to the live folder.

    python analysis/52_forecast_v3.py fit points | fit avail   # once, seasons before 2026-27 -> data/models_v3/
    python analysis/52_forecast_v3.py check                    # production inputs refitted without 2025-26 and scored on it
    python analysis/52_forecast_v3.py odds                     # fetch the next gameweek's match odds
    python analysis/52_forecast_v3.py forecast [--dry-run] [--snapshot X] [--no-own-odds]

1. Starts and minutes in all competitions (51_squad_v3.py) enter the availability model.
2. FPL's injury flags are inputs of that model instead of a multiplier; ruled-out players stay at zero and each team is rebalanced.
3. A match's own odds replace the ratings-based team rates, with the points model that was fitted on such odds.
Later gameweeks are v2's, unchanged (its availability, flag rule and team rates), and so is everything else: 49_forecast_v2.py runs with
the three steps replaced, all its gates included, plus the V3 gates below. A failed gate writes nothing.
A match without usable odds keeps v2's rates and model; the run says which. Evidence: docs/OUTSIDE_DATA_RESULTS.md, docs/MODEL_V3.md.
Research scored flags 24 h before the deadline, so the forecast that counts is the one made about a day before it.
"""
import hashlib
import importlib.util
import json
import pickle
import re
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT, ODDS = DATA / "models_v3", DATA / "raw" / "own_odds"


def load_mod(name, path):
    sp = importlib.util.spec_from_file_location(name, ROOT / path)
    m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m)
    return m


F49 = load_mod("f49", "analysis/49_forecast_v2.py")
SQ = load_mod("sq51", "analysis/51_squad_v3.py")
F26, V, T, SEASON, KEY = F49.F26, F49.V, F49.T, F49.SEASON, F49.KEY
F49.FORECASTS = F26.FORECASTS = DATA / "forecasts_v3"
STATUS = {"a": 0, "d": 1, "i": 2, "s": 3, "n": 4, "u": 5}
FLAGS = ["f_k", "f_cop", "f_back", "f_age", "f_status", "f_k1", "f_k2", "f_vac", "f_vac_team"]


# ------------------------------------------------------------------ flags as model inputs (research/75)
def flag_table(q):
    """q: status (missing = no flag history), chance_of_playing_next_round, news, news_added, snapshot_utc, kickoff_time (naive UTC)."""
    q = q.reset_index(drop=True)
    has, noted = q.status.notna().to_numpy(), (q.news.fillna("") != "").to_numpy()
    k, back = np.where(has, 1., np.nan), np.full(len(q), np.nan)
    for i in np.flatnonzero(has & noted):
        m = F26.RETURN.search(q.news[i])
        if m:
            b = pd.Timestamp(f"{m.group(1)} {m.group(2)} {q.snapshot_utc[i].year}")
            if b < q.snapshot_utc[i] - pd.Timedelta(days=60):
                b = b + pd.DateOffset(years=1)
            back[i] = (b - q.kickoff_time[i]).total_seconds() / 86400
            if back[i] > 0:
                k[i] = 0
    c = q.chance_of_playing_next_round.to_numpy(float) / 100
    out = q.status.isin(["i", "s", "n", "u"]).to_numpy() & np.isnan(back)
    k = np.where(has & (k > 0), np.where(out, 0, np.fmin(k, np.nan_to_num(c, nan=1.))), k)
    age = (q.snapshot_utc - pd.to_datetime(q.news_added, utc=True, errors="coerce").dt.tz_localize(None)).dt.total_seconds() / 86400
    return pd.DataFrame({"f_k": k, "f_cop": np.where(has, np.nan_to_num(c, nan=1.), np.nan), "f_back": back,
                         "f_age": np.where(has & noted, age, np.nan), "f_status": np.where(has, q.status.map(STATUS), np.nan)})


def vacated(d, fl, sq):
    """Recent starts of team-mates who are out: at the same detailed position, and in the whole squad."""
    v = pd.Series(sq.t_st5.fillna(0).to_numpy(float) * (1 - fl.f_k.to_numpy()))
    g = [pd.Series(x.to_numpy()) for x in (d.season, d.fixture, d.was_home, sq.fp)]
    return pd.DataFrame({"f_vac": v.groupby(g).transform("sum", min_count=1) - v, "f_vac_team": v.groupby(g[:3]).transform("sum", min_count=1) - v})


def design(X2, sq, fl):
    X = pd.concat([X2.reset_index(drop=True), sq[[c for c in sq if c.startswith("t_")]].astype(float).reset_index(drop=True), fl[FLAGS].reset_index(drop=True)], axis=1)
    return X


def training_design():
    d = F49.training_rows()
    d["kickoff_time"] = pd.to_datetime(d.kickoff_time, utc=True).dt.tz_localize(None)
    f = sorted(OUT.glob("squad_train_*.parquet"))
    sq = d[KEY].merge(pd.concat([pd.read_parquet(x) for x in f]).drop(columns="round"), on=KEY, how="left", validate="1:1")
    sq["fp"] = sq.fp.fillna(d.position)
    h = pd.read_parquet(DATA / "interim" / "hist_flags_transfers.parquet")
    h = h[h.best & (h.target_h == 24) & (h.season < SEASON)].drop_duplicates(["season", "round", "element"])
    k = ["season", "round", "element"]
    q = d[k + ["kickoff_time"]].merge(h[k + ["status", "chance_of_playing_next_round", "news", "news_added", "snapshot_utc"]], on=k, how="left")
    fl = flag_table(q)
    pv = d[["season", "code", "round"]].assign(k=fl.f_k.to_numpy()).drop_duplicates(["season", "code", "round"])
    for i in (1, 2):
        pv[f"f_k{i}"] = pv.groupby(["season", "code"]).k.shift(i)
    fl = fl.join(d[["season", "code", "round"]].merge(pv.drop(columns="k"), on=["season", "code", "round"], how="left")[["f_k1", "f_k2"]])
    fl = fl.join(vacated(d, fl, sq))
    return d, design(F49.avail_design(d), sq, fl), F49.A30.classes(d), fl


def fit_avail(X, y):
    return [F49.HistGradientBoostingClassifier(max_iter=it, learning_rate=lr, max_leaf_nodes=lv, min_samples_leaf=ms, l2_regularization=l2,
                                               random_state=s, max_bins=128).fit(X, y)
            for s, it, lr, lv, ms, l2 in ((2, 350, .035, 10, 300, 10), (3, 250, .05, 8, 400, 20), (1, 220, .05, 16, 200, 5))]


def fit(what):
    now = pd.Timestamp.now(tz="UTC").isoformat(timespec="seconds")
    if what == "avail":
        d, X, y, _ = training_design()
        assert d.season.max() < SEASON
        sha = hashlib.sha256(pd.util.hash_pandas_object(X, index=False).to_numpy().tobytes()).hexdigest()[:16]
        pickle.dump({"models": fit_avail(X, y), "columns": list(X.columns), "n_train": len(X), "x_hash": sha, "created_utc": now},
                    open(OUT / f"availability_{SEASON}.pkl", "wb"), protocol=5)
        print(f"fitted availability on {len(X):,} rows, {X.shape[1]} inputs")
        return
    d = F49.training_rows()                               # as 49's fit, with each match's own odds as the team rates
    o = pd.read_parquet(F49.RES / "extra.parquet", columns=KEY + ["odds_f", "odds_a"]).rename(columns={"odds_f": "lam_f", "odds_a": "lam_a"})
    d = d.merge(o, on=KEY, how="left", validate="1:1")
    H = pd.read_parquet(F49.RES / "split_half.parquet")
    assert H.season.max() == 2025 and d.lam_f.notna().all() and d.season.max() < SEASON
    pool = pd.concat([pd.read_parquet(F49.RES / f"idx_v2_odds_{t}-{(t + 1) % 100:02d}.parquet") for t in range(2019, 2026)])
    M = {**V.fit_season(d[d.minutes > 0].reset_index(drop=True), SEASON, H, V.LIVE, pool), "fingerprint": F49.X13.frame_fingerprint(d[F49.FP_COLS]), "tag": "v3_odds", "created_utc": now}
    M["cfg"] = F49.asdict(V.LIVE)
    pickle.dump(M, open(OUT / f"points_odds_{SEASON}.pkl", "wb"), protocol=5)
    print("fitted the points model on own-match odds")


def check(ts="2025-26"):
    """The production design refitted without ts and scored on it, unbalanced, against the research numbers' inputs."""
    d, X, y, fl = training_design()
    tr, te = (d.season < ts).to_numpy(), (d.season == ts).to_numpy()
    r = pd.read_parquet(F49.RES / f"tmL_{ts}.parquet")
    r = d.loc[te, KEY].merge(r, on=KEY, how="left", validate="1:1")
    P = sum(m.predict_proba(X[te]) for m in fit_avail(X[tr], y[tr])) / 3
    P[(fl.f_k[te] == 0).to_numpy()] = [1, 0, 0]
    g = pd.factorize(d.fixture[te].astype(str) + d.was_home[te].astype(str))[0]
    R = load_mod("r43", "analysis/research/43_full.py")
    s, u, n = R.balance(P[:, 1], P[:, 2], P[:, 0], g, R.nsub(ts))
    a, h, i = np.c_[n, s, u], r.has.astype(bool).to_numpy(), np.arange(te.sum())
    b = r[["live_learn_n", "live_learn_s", "live_learn_u"]].to_numpy()
    ll = lambda p: -np.log(np.clip(p[i, y[te]], 1e-6, 1))[h].mean()
    print(f"{ts}: log loss production {ll(a):.4f}, research {ll(b):.4f}; mean |difference in P(start)| {np.abs(a[h, 1] - b[h, 1]).mean():.4f}")


# ------------------------------------------------------------------ this gameweek's match odds
API_NAME = {"Brighton and Hove Albion": "Brighton", "Wolverhampton Wanderers": "Wolverhampton Wanderers", "AFC Bournemouth": "Bournemouth", "Leeds United": "Leeds",
            "Tottenham Hotspur": "Tottenham", "West Ham United": "West Ham", "Leicester City": "Leicester", "Ipswich Town": "Ipswich", "Coventry City": "Coventry", "Hull City": "Hull",
            "Norwich City": "Norwich", "Luton Town": "Luton", "Stoke City": "Stoke", "Swansea City": "Swansea", "Cardiff City": "Cardiff"}


def fetch_own_odds():
    """Average pre-match odds (1X2, over/under 2.5) of the coming matches: football-data.co.uk's fixture list, then The Odds API
    (UK and European books, some offer no 2.5 line; costs 4 credits). Saves one timestamped csv: source, home, away, kickoff, H, D, A, O, U."""
    import io
    import requests
    ODDS.mkdir(parents=True, exist_ok=True)
    rows = []
    try:
        t = requests.get("https://football-data.co.uk/fixtures.csv", headers={"User-Agent": "research-script"}, timeout=60)
        t.raise_for_status()
        f = pd.read_csv(io.StringIO(t.content.decode("utf-8-sig", "replace")))
        f = f[f.Div == "E0"]
        k = pd.to_datetime(f.Date + " " + f.Time, dayfirst=True).dt.tz_localize("Europe/London").dt.tz_convert("UTC").dt.tz_localize(None)
        rows.append(pd.DataFrame({"source": "football-data", "home": f.HomeTeam.replace(T.NAME), "away": f.AwayTeam.replace(T.NAME), "kickoff": k, "H": f.AvgH, "D": f.AvgD, "A": f.AvgA, "O": f["Avg>2.5"], "U": f["Avg<2.5"]}))
    except Exception as e:  # noqa: BLE001
        print(f"football-data fixture odds unusable: {type(e).__name__}: {e}")
    key = re.search(r"^ODDS_API(?:_KEY)?=(\S+)", (ROOT / ".env").read_text(), re.M) if (ROOT / ".env").exists() else None
    if key:
        try:
            r = requests.get("https://api.the-odds-api.com/v4/sports/soccer_epl/odds", timeout=60,
                             params={"apiKey": key.group(1), "regions": "uk,eu", "markets": "h2h,totals", "oddsFormat": "decimal"})
            if r.status_code != 200:
                raise RuntimeError(f"HTTP {r.status_code}")          # never print the request: it holds the key
            for e in r.json():
                p = {x: [] for x in "HDAOU"}
                for m in (m for b in e["bookmakers"] for m in b["markets"]):
                    for o in m["outcomes"]:
                        c = {"Over": "O", "Under": "U"}.get(o["name"]) if m["key"] == "totals" and o.get("point") == 2.5 else {e["home_team"]: "H", e["away_team"]: "A", "Draw": "D"}.get(o["name"]) if m["key"] == "h2h" else None
                        if c:
                            p[c].append(o["price"])
                if all(p.values()):
                    rows.append(pd.DataFrame([{"source": "odds-api", "home": API_NAME.get(e["home_team"], e["home_team"]), "away": API_NAME.get(e["away_team"], e["away_team"]),
                                               "kickoff": pd.Timestamp(e["commence_time"]).tz_localize(None), **{c: float(np.mean(v)) for c, v in p.items()}}]))
            print("The Odds API credits left:", r.headers.get("x-requests-remaining"))
        except Exception as e:  # noqa: BLE001
            print(f"The Odds API unusable: {type(e).__name__}" + (f" {e}" if isinstance(e, RuntimeError) else ""))
    o = pd.concat(rows, ignore_index=True) if rows else pd.DataFrame()
    if len(o):
        f = ODDS / f"own_{datetime.now(timezone.utc):%Y%m%dT%H%M%SZ}.csv"
        o.to_csv(f, index=False)
        print("wrote", f.name, o.groupby("source").size().to_dict())


def own_rates(fixtures, t, deadline, snap_t):
    """{fixture: (home rate, away rate)} for gameweek t from the newest saved odds, at most 5 days older than the snapshot."""
    tx = pd.read_csv(DATA / "crosswalk" / "team_crosswalk.csv")
    name = tx[tx.season == SEASON].set_index("fpl_team_id").us_team
    out, src = {}, {}
    now = datetime.now(timezone.utc).replace(tzinfo=None)
    for f in sorted(ODDS.glob("own_*.csv"), reverse=True):
        at = pd.Timestamp(datetime.strptime(f.stem[4:], "%Y%m%dT%H%M%SZ"))
        if at > min(now, deadline) or at < snap_t - pd.Timedelta(days=5):
            continue
        o = pd.read_csv(f, parse_dates=["kickoff"])
        bad = set(o.home) | set(o.away)
        bad -= set(name)
        if bad:
            print("odds team names not in the crosswalk, their matches are not used:", sorted(bad))
        P = 1 / o[list("HDAOU")].astype(float)
        m1, m2 = P[["H", "D", "A"]].sum(axis=1), P[["O", "U"]].sum(axis=1)
        ok = (P.notna().all(axis=1) & (P < 1).all(axis=1) & m1.between(.98, 1.2) & m2.between(.98, 1.2)).to_numpy()
        lam = np.full((len(o), 2), np.nan)
        if ok.any():
            lam[ok] = T.implied(np.c_[P[["H", "D", "A"]].div(m1, axis=0), P[["O", "U"]].div(m2, axis=0)][ok])
        for x in (x for x in fixtures if x["event"] == t and not x["finished"] and x["id"] not in out):
            ko = pd.Timestamp(x["kickoff_time"]).tz_localize(None)
            z = ((o.home == name[x["team_h"]]) & (o.away == name[x["team_a"]]) & ((o.kickoff - ko).abs() < pd.Timedelta(hours=36))).to_numpy() & ok
            if z.any():
                i = int(np.flatnonzero(z)[0])               # football-data rows come first
                out[x["id"]], src[x["id"]] = tuple(lam[i]), f"{o.source[i]} {at:%d %b %H:%M}"
    return out, src


# ------------------------------------------------------------------ live inputs of the availability model
def previous_flags(boot, t):
    """f_k one and two gameweeks ago, from the archived snapshot nearest to 24 h before each deadline (and before it)."""
    snaps = [(p, pd.Timestamp(datetime.strptime(p.name, "%Y%m%dT%H%M%SZ"))) for p in (DATA / "raw" / "fpl_api").iterdir() if re.fullmatch(r"\d{8}T\d{6}Z", p.name) and (p / "bootstrap.json").exists()]
    out = {}
    for i, r in ((1, t - 1), (2, t - 2)):
        ev = next((e for e in boot["events"] if e["id"] == r), None)
        if ev is None:
            continue
        dl = pd.Timestamp(ev["deadline_time"]).tz_localize(None)
        near = [(abs((dl - s) / pd.Timedelta(hours=1) - 24), p, s) for p, s in snaps if s < dl and dl - s < pd.Timedelta(hours=96)]
        if not near:
            print(f"no FPL snapshot in the 4 days before the GW{r} deadline: that week's flags are left missing")
            continue
        _, p, s = min(near, key=lambda x: x[0])
        b, fx = json.load(open(p / "bootstrap.json", encoding="utf-8")), json.load(open(p / "fixtures.json", encoding="utf-8"))
        ko = {}
        for x in fx:
            if x["event"] == r:
                for tm in (x["team_h"], x["team_a"]):
                    ko[tm] = min(ko.get(tm, pd.Timestamp.max), pd.Timestamp(x["kickoff_time"]).tz_localize(None))
        e = pd.DataFrame(b["elements"])
        e = e[e.team.isin(list(ko))]
        out[f"f_k{i}"] = pd.Series(flag_table(e.assign(snapshot_utc=s, kickoff_time=e.team.map(ko))[["status", "chance_of_playing_next_round", "news", "news_added", "snapshot_utc", "kickoff_time"]]).f_k.to_numpy(), index=e.id.to_numpy())
    return out


def live_squad(d, boot, fixtures, deadline):
    """Squad features for the rows of d (one gameweek) and what they rest on."""
    a, g, v, players = SQ.load_base()
    tx = pd.read_csv(DATA / "crosswalk" / "team_crosswalk.csv")
    clubs = pd.read_parquet(OUT / "squad_clubs.parquet").set_index("team").club.to_dict()
    us = tx[tx.season == SEASON].set_index("fpl_team_id").us_team
    club = {i: int(clubs.get(n, -5 * 10 ** 6 - i)) for i, n in us.items()}
    el = pd.DataFrame(boot["elements"])
    pid = SQ.match_codes(el, players)
    ids = {int(e): pid.get(int(c), SQ.SYN + int(c)) for e, c in zip(el.id, el.code)}
    fx = pd.DataFrame([x for x in fixtures if x["event"]]).set_index("id")
    day = pd.to_datetime(fx.kickoff_time, utc=True).dt.tz_localize(None).dt.normalize()
    m = pd.read_parquet(DATA / "analysis" / "master.parquet", columns=KEY + ["code", "was_home", "minutes", "started"])
    m = m[(m.season == SEASON) & (m.minutes > 0)].copy()
    m["player_id"] = [ids.get(int(e), pid.get(int(c), SQ.SYN + int(c))) for e, c in zip(m.element, m.code)]
    m["club"] = [club[fx.team_h[f] if h else fx.team_a[f]] for f, h in zip(m.fixture, m.was_home.astype(bool))]
    m["date"] = m.fixture.map(day)
    import core_insights as CI
    try:
        sha = CI.update_repo()
    except Exception as e:  # noqa: BLE001
        print(f"Core-Insights not updated ({type(e).__name__}); using the last copy")
        sha = CI.git("rev-parse", "origin/HEAD").strip()
    tc = {int(x["code"]): club[x["id"]] for x in boot["teams"]}
    app, cg = SQ.assemble(SEASON, m, tc, ids, sha)
    played = {f for f in m.fixture.unique()}
    lg = pd.DataFrame({"game_id": [-f for f in fx.index], "date": day.to_numpy(), "competition_id": "GB1", "home_club_id": fx.team_h.map(club).to_numpy(), "away_club_id": fx.team_a.map(club).to_numpy()})
    x = d[KEY + ["round", "code", "was_home", "position", "kickoff_time"]].copy()
    x["kickoff_time"] = pd.to_datetime(x.kickoff_time, utc=True).dt.tz_localize(None)
    x["deadline"], x["was_home"] = deadline, x.was_home.astype(bool)
    x["player_id"] = x.element.map(ids).astype("int64")
    x["club"] = [club[fx.team_h[f] if h else fx.team_a[f]] for f, h in zip(x.fixture, x.was_home)]
    x["birth_date"] = x.element.map(el.set_index("id").birth_date)
    s = SQ.features(x, pd.concat([a, app], ignore_index=True), pd.concat([g, cg, lg], ignore_index=True), v, players)
    before = cg[cg.date < deadline.normalize()]
    n11 = app[app.game_id.isin(before.game_id)].groupby("game_id").size()
    info = {"core_insights": sha[:8], "cup_matches": len(before), "cup_matches_without_lineups": int((~before.game_id.isin(n11.index)).sum()),
            "league_matches": len(played), "new_clubs": sorted(us[i] for i in club if club[i] < -10 ** 6), "players_not_in_dataset": int((x.player_id >= SQ.SYN).sum()), "players": len(x)}
    return s, info


# ------------------------------------------------------------------ forecast: 49's run with three steps replaced
def forecast(args):
    own = "--no-own-odds" not in args
    st = {"gates": [], "X": None}
    snap, boot, fixtures = F26.latest_snapshot(args[args.index("--snapshot") + 1] if "--snapshot" in args else None)
    snap_t = pd.Timestamp(datetime.strptime(snap.name, "%Y%m%dT%H%M%SZ"))
    A = pickle.load(open(OUT / f"availability_{SEASON}.pkl", "rb"))
    MO = pickle.load(open(OUT / f"points_odds_{SEASON}.pkl", "rb"))
    MO["cfg"] = V.Cfg(**MO["cfg"])
    rates0, sim0, design0, flags0, write0 = F49.match_rates, F49.simulate, F49.avail_design, F26.apply_flags, F26.write

    def gate(name, ok, detail=""):
        st["gates"].append((name, bool(ok), detail))
        print(("PASS " if ok else "FAIL ") + name + ("  " + detail if detail else ""), flush=True)
        if not ok:
            sys.exit("V3 GATE FAILED: nothing written")

    def match_rates(d, fx, rounds, deadline):
        lf, la, lag, note = rates0(d, fx, rounds, deadline)
        st.update(own={}, deadline=deadline)
        if own:
            r, src = own_rates(fx, rounds[0], deadline, snap_t)
            k = d.fixture.isin(list(r)).to_numpy()
            h = d.was_home.astype(bool).to_numpy()
            if k.any():
                z = np.array([r[f] if q else r[f][::-1] for f, q in zip(d.fixture[k], h[k])])
                lf, la = lf.copy(), la.copy()
                st["move"] = float(np.abs(np.log(z[:, 0] / lf[k])).max())
                lf[k], la[k] = z[:, 0], z[:, 1]
            st["own"] = src
        n = sum(x["event"] == rounds[0] and not x["finished"] for x in fx)
        return lf, la, lag, note + f"\nown odds for {len(st['own'])} of {n} GW{rounds[0]} matches ({', '.join(sorted(set(st['own'].values()))) or 'none'})"

    def simulate(M, S, rng, J=40):
        k = S.sim_fixture.map(dict.fromkeys(st["own_ids"](S), True)).fillna(False).to_numpy(bool)
        if not k.any() or M["tag"] != "v2":
            if k.any():
                print("v2's own odds are unusable, so the model without odds is used for every match")
                st["own"] = {}
            return sim0(M, S, rng, J)
        parts = [sim0(m, S[q].reset_index(drop=True), rng, J).set_index(np.flatnonzero(q)) for m, q in ((MO, k), (M, ~k)) if q.any()]
        return pd.concat(parts).sort_index().set_index(S.index)

    st["own_ids"] = lambda S: S.sim_fixture[S.fixture.isin(list(st.get("own", {})))].unique()

    def avail_design(z):
        X = design0(z)
        st["X"] = X.set_index(z.index)
        return X

    def apply_flags(out, el, snap_time, t):
        o = flags0(out, el, snap_time, t)                 # every later gameweek: v2's rule
        k = (o["round"] == t).to_numpy()
        d = o[k]
        sq, info = live_squad(d.reset_index(drop=True), boot, fixtures, st["deadline"])
        sq = sq.reset_index(drop=True)
        e = el.loc[d.element]
        ko = pd.to_datetime(d.kickoff_time, utc=True).dt.tz_localize(None)
        fl = flag_table(pd.DataFrame({"status": e.status.to_numpy(), "chance_of_playing_next_round": e.chance_of_playing_next_round.to_numpy(float), "news": e.news.to_numpy(),
                                      "news_added": e.news_added.to_numpy(), "snapshot_utc": snap_time, "kickoff_time": ko.to_numpy()}))
        pv = previous_flags(boot, t)
        for c in ("f_k1", "f_k2"):
            fl[c] = d.element.map(pv[c]).to_numpy(float) if c in pv else np.nan
        fl = fl.join(vacated(d, fl, sq))
        X = design(st["X"].loc[d.index], sq, fl)
        gate("V3 availability inputs are the fitted ones", list(X.columns) == A["columns"], f"{X.shape[1]} inputs; fitted {A['created_utc']}")
        gate("V3 cup line-ups present", info["cup_matches_without_lineups"] <= max(2, .1 * info["cup_matches"]), json.dumps(info))
        reg = (d.L180_log > np.log1p(5)).to_numpy()            # about five or more full matches in recent form
        gate("V3 squad features known for the regular players", reg.sum() >= 150 and (sq.t_known[reg] == 1).mean() > .98, f"{int((sq.t_known[reg] == 1).sum())} of {int(reg.sum())}")
        P = sum(m.predict_proba(X) for m in A["models"]) / len(A["models"])
        zero = (fl.f_k == 0).to_numpy()
        same = float(np.mean(zero == (d.flag_scale == 0).to_numpy()))
        gate("V3 ruled-out players are the ones the flag rule rules out", same == 1, f"{int(zero.sum())} players")
        for i, c in enumerate(("p_none", "p_start", "p_sub")):
            o.loc[k, c + "_model"] = P[:, i]
            o.loc[k, c] = np.where(zero, float(i == 0), P[:, i])
        st["info"], st["inputs"] = info, pd.concat([d[KEY].reset_index(drop=True), X], axis=1)
        return o

    def write(out, el, boot_, fx, season, t, deadline, rounds, name, M, gates, n_sub):
        M = {**M, "tag": "v3" if st.get("own") else "v3_no_own_odds"}
        write0(out, el, boot_, fx, season, t, deadline, rounds, name, M, gates + st["gates"], n_sub)
        st["inputs"].to_parquet(F26.FORECASTS / f"inputs_{season}_gw{t:02d}_{name}.parquet", index=False)
        (F26.FORECASTS / f"inputs_{season}_gw{t:02d}_{name}.json").write_text(json.dumps({"own_odds": {str(k): v for k, v in st.get("own", {}).items()}, **st["info"]}, indent=1), encoding="utf-8")

    F49.match_rates, F49.simulate, F49.avail_design, F26.apply_flags, F26.write = match_rates, simulate, avail_design, apply_flags, write
    F49.forecast([a for a in args if a not in ("--live", "--no-own-odds")])


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"fit": lambda: fit(sys.argv[2]), "check": check, "odds": fetch_own_odds, "forecast": lambda: forecast(sys.argv[2:])}.get(cmd, lambda: print(__doc__))()
