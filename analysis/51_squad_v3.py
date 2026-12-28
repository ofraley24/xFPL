#!/usr/bin/env python3
"""Model v3 squad features: starts and minutes in ALL competitions, as of a deadline (from research/73, appearances only).

    python analysis/51_squad_v3.py base          # once: Transfermarkt-derived CC0 history to 2026-06-30 -> data/models_v3/squad_*.parquet
    python analysis/51_squad_v3.py train         # features of 2016-17..2025-26, as they would have been available live
    python analysis/51_squad_v3.py rebuild       # 2025-26 rebuilt from the live sources (FPL + Core-Insights), to test the live path

Live sources: league starts and minutes from the FPL tables; cups and Europe from FPL-Core-Insights (player ids are FPL's).
What the live season lacks is withheld from every training season too: market value and detailed position are those known on 1 July of
the season (position falls back to the player's listed one, then the FPL position); manager changes are left out.
Only matches dated before the day of the deadline are used. A club's later cup matches enter as fixtures (dates) only.
"""
import re
import sys
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RES, OUT, TM = DATA / "research", DATA / "models_v3", DATA / "raw" / "transfermarkt_datasets"
sys.path.insert(0, str(ROOT / "pipeline"))
KEY = ["season", "element", "fixture"]
FP = {"Goalkeeper": "GK", "Centre-Back": "CB", "Left-Back": "FB", "Right-Back": "FB", "Defensive Midfield": "DM", "Central Midfield": "CM",
      "Attacking Midfield": "AM", "Left Midfield": "W", "Right Midfield": "W", "Left Winger": "W", "Right Winger": "W", "Second Striker": "CF", "Centre-Forward": "CF"}
SIDE = {"Left-Back": "LB", "Right-Back": "RB", "Left Midfield": "LW", "Left Winger": "LW", "Right Midfield": "RW", "Right Winger": "RW"}
FALLBACK = {"GKP": "GK", "DEF": "CB", "MID": "CM", "FWD": "CF"}
COMP = {"champions-league": "CL", "europa-league": "EL", "conference-league": "UCOL", "efl-cup": "CGB", "fa-cup": "FAC"}
D1, SYN = np.timedelta64(1, "D"), 10 ** 9            # SYN + FPL code: id of a player the dataset does not know


def norm(s):
    s = str(s).replace("ø", "o").replace("ł", "l").replace("đ", "d").replace("Ø", "O")
    return re.sub("[^a-z ]", "", unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode().lower().replace("-", " "))


def base():
    """History files that never change during the season."""
    OUT.mkdir(parents=True, exist_ok=True)
    end = pd.Timestamp("2026-07-01")
    p = pd.read_csv(TM / "players.csv.gz", low_memory=False, usecols=["player_id", "name", "last_season", "sub_position", "date_of_birth"])
    p["date_of_birth"] = pd.to_datetime(p.date_of_birth, errors="coerce")
    p.to_parquet(OUT / "squad_players.parquet", index=False)
    g = pd.read_parquet(RES / "tm_games.parquet", columns=["game_id", "date", "competition_id", "home_club_id", "away_club_id"])
    assert g.date.max() < end
    epl = set(pd.read_parquet(RES / "tm_lineups.parquet", columns=["player_id"]).player_id)
    keep = epl | set(p[p.last_season >= 2024].player_id)
    clubs = set(pd.read_parquet(RES / "tm_fixture_xw.parquet").home_club_id.dropna().astype(int))
    a = pd.read_csv(TM / "appearances.csv.gz", usecols=["game_id", "player_id", "minutes_played"]).drop_duplicates(["game_id", "player_id"])
    L = []
    for c in pd.read_csv(TM / "game_lineups.csv.gz", chunksize=500_000, low_memory=False, usecols=["game_id", "player_id", "club_id", "type", "position"]):
        L.append(c[c.player_id.isin(keep) | c.club_id.isin(clubs)])
    l = pd.concat(L).drop_duplicates(["game_id", "player_id"]).merge(a, on=["game_id", "player_id"], how="left").merge(g[["game_id", "date", "competition_id"]], on="game_id")
    l["st"], l["mp"] = (l.type == "starting_lineup").astype(float), l.minutes_played.fillna(0).astype(float)
    l = l[(l.st == 1) | (l.mp > 0)][["game_id", "player_id", "club_id", "date", "competition_id", "st", "mp", "position"]]
    l.to_parquet(OUT / "squad_apps.parquet", index=False)
    g[g.home_club_id.isin(clubs) | g.away_club_id.isin(clubs)].to_parquet(OUT / "squad_games.parquet", index=False)
    v = pd.read_csv(TM / "player_valuations.csv.gz", usecols=["player_id", "date", "market_value_in_eur"], parse_dates=["date"])
    v[v.player_id.isin(keep) & (v.date < end)].to_parquet(OUT / "squad_values.parquet", index=False)
    pd.read_parquet(RES / "tm_player_xw.parquet")[["code", "player_id"]].to_parquet(OUT / "squad_codes.parquet", index=False)
    fx = pd.read_parquet(RES / "tm_fixture_xw.parquet")
    c = pd.concat([fx[["home_team", "home_club_id"]].set_axis(["team", "club"], axis=1), fx[["away_team", "away_club_id"]].set_axis(["team", "club"], axis=1)]).dropna().drop_duplicates()
    c.astype({"club": int}).to_parquet(OUT / "squad_clubs.parquet", index=False)
    print(f"{len(l):,} appearances of {l.player_id.nunique():,} players; {len(c)} clubs; last match {l.date.max():%Y-%m-%d}")


def load_base(before=None):
    a, g, v = (pd.read_parquet(OUT / f"squad_{k}.parquet") for k in ("apps", "games", "values"))
    if before is not None:
        a, g, v = a[a.date < before], g[g.date < before], v[v.date < before]
    return a, g, v, pd.read_parquet(OUT / "squad_players.parquet")


def match_codes(el, players):
    """FPL code -> dataset player id: the research crosswalk, then same birth date and a similar name."""
    xw = pd.read_parquet(OUT / "squad_codes.parquet").set_index("code").player_id
    out = {int(c): int(xw[c]) for c in el.code if c in xw.index}
    used, by = set(xw), {k: v for k, v in players.dropna(subset=["date_of_birth"]).groupby("date_of_birth")}
    for e in el[~el.code.isin(list(out))].itertuples():
        q = by.get(pd.Timestamp(e.birth_date)) if isinstance(getattr(e, "birth_date", None), str) else None
        if q is None:
            continue
        full, web = norm(f"{e.first_name} {e.second_name}"), norm(e.web_name)
        s = [max(SequenceMatcher(None, full, n).ratio(), SequenceMatcher(None, web, n).ratio(),
                 len(set(n.split()) & set(f"{full} {web}".split())) / max(len(n.split()), 1)) for n in map(norm, q.name)]
        i = int(np.argmax(s))
        if s[i] >= .5 and q.player_id.iloc[i] not in used:
            out[int(e.code)] = int(q.player_id.iloc[i])
            used.add(q.player_id.iloc[i])
    return out


def live_matches(season, league, sha=None):
    """This season's matches in the dataset's layout. league: one row per player and finished league fixture with player_id, club,
    opp_club, date, started, minutes, element, fixture. Cups and Europe come from Core-Insights. Returns (appearances, games)."""
    import core_insights as CI
    sha = sha or CI.update_repo()
    ci = f"{season[:4]}-{int(season[:4]) + 1}"
    files = set(CI.git("ls-tree", "-r", "--name-only", sha, f"data/{ci}/").splitlines())
    M, P = [], []
    for w in range(39):
        for kind, acc in (("matches", M), ("playermatchstats", P)):
            f = f"data/{ci}/By Gameweek/GW{w}/{kind}.csv"
            if f in files:
                acc.append(CI.csv(sha, f))
    M = pd.concat(M, ignore_index=True).drop_duplicates("match_id", keep="last")
    P = pd.concat(P, ignore_index=True).drop_duplicates(["match_id", "player_id"], keep="last")
    unknown = set(M.tournament) - set(COMP) - {"prem", "friendly", "friendlies", "community-shield"}
    if unknown:
        print("Core-Insights competitions not used:", sorted(unknown))
    teams = CI.csv(sha, f"data/{ci}/teams.csv").set_index("code").name
    M = M[M.tournament.isin(COMP)].copy()
    if M.kickoff_time.isna().any():
        print("Core-Insights cup matches without a date, not used:", int(M.kickoff_time.isna().sum()))
        M = M[M.kickoff_time.notna()]
    M["date"] = pd.to_datetime(M.kickoff_time).dt.normalize().astype("datetime64[ns]")
    M["game_id"] = -np.arange(1, len(M) + 1) - 10 ** 6
    M["competition_id"] = M.tournament.map(COMP)
    lg = league.assign(game_id=-league.fixture, competition_id="GB1", st=league.started.astype(float), mp=league.minutes.astype(float))
    return M, P, teams, lg


def cups(M, P, code_club, lg, ids):
    """Cup and European appearances with the player's club on that day: the only Premier League club in the match, or the club of
    his nearest league match when both are."""
    M = M.assign(h=M.home_team.map(code_club), a=M.away_team.map(code_club))
    q = P[P.minutes_played > 0].merge(M[["match_id", "game_id", "date", "competition_id", "h", "a", "finished"]], on="match_id")
    q = q[q.finished.astype(str).str.lower().eq("true") & q.player_id.isin(list(ids))].copy()
    q["pid"] = q.player_id.astype(int).map(ids)
    near = {p: (x.date.to_numpy(), x.club.to_numpy()) for p, x in lg.sort_values("date").groupby("player_id")}
    def club(r):
        if pd.isna(r.h) or pd.isna(r.a):
            return r.h if pd.isna(r.a) else r.a
        z = near.get(r.pid)
        return np.nan if z is None else z[1][np.abs(z[0] - np.datetime64(r.date)).argmin()]
    q["club"] = [club(r) for r in q.itertuples()]
    q = q[(q.club == q.h) | (q.club == q.a)]
    s0 = q.start_min.fillna(99).eq(0)
    rk = q.minutes_played.where(s0).groupby([q.game_id, q.club]).rank(ascending=False, method="first")
    q["st"] = (s0 & (rk <= 11)).astype(float)
    app = q[["game_id", "pid", "club", "date", "competition_id", "st", "minutes_played"]].set_axis(["game_id", "player_id", "club_id", "date", "competition_id", "st", "mp"], axis=1)
    g = M[["game_id", "date", "competition_id", "h", "a"]].set_axis(["game_id", "date", "competition_id", "home_club_id", "away_club_id"], axis=1)
    return app, g


def features(d, apps, games, values, players):
    """d: rows to describe (KEY, was_home, position, deadline, kickoff_time, player_id, club; birth_date optional)."""
    a = apps.assign(fp=apps.position.map(FP), sp=apps.position.map(SIDE).fillna(apps.position.map(FP))).sort_values(["date", "game_id"], kind="stable")
    n11 = a.groupby(["game_id", "club_id"]).st.sum()
    full = pd.MultiIndex.from_tuples([k for k, v, in n11.items() if (v == 11 if k[0] > 0 else v >= 8)], names=["game_id", "club"])
    C = pd.concat([games[["game_id", "date", "competition_id", s]].rename(columns={s: "club"}) for s in ("home_club_id", "away_club_id")]).sort_values(["date", "game_id"], kind="stable")
    C = C[C.club.isin(d.club.unique())]
    C["rec"] = pd.MultiIndex.from_frame(C[["game_id", "club"]]).isin(full)
    CG, LG = {k: v for k, v in C.groupby("club")}, {k: v for k, v in a[a.club_id.isin(d.club.unique())].groupby("club_id")}
    PL = {k: (v.date.to_numpy(), v.st.to_numpy(), v.mp.to_numpy(), v.club_id.to_numpy(), v.fp.to_numpy(object), v.sp.to_numpy(object))
          for k, v in a[a.player_id.isin(d.player_id.unique())].groupby("player_id")}
    VL = {k: (v.date.to_numpy(), v.market_value_in_eur.to_numpy(float)) for k, v in values[values.player_id.isin(d.player_id.unique())].sort_values("date").groupby("player_id")}
    pl = players.set_index("player_id")
    dob, psub, pside = pl.date_of_birth, pl.sub_position.map(FP), pl.sub_position.map(SIDE).fillna(pl.sub_position.map(FP))
    none, out = a.iloc[:0], []
    for (s, f, h), x in d.groupby(["season", "fixture", "was_home"]):
        dl, ko, club = np.datetime64(x.deadline.iloc[0], "D"), np.datetime64(x.kickoff_time.iloc[0], "D"), x.club.iloc[0]
        july = np.datetime64(f"{s[:4]}-07-01")
        c = CG[club]
        cd = c.date.to_numpy()
        past = c[(cd < dl) & (cd >= dl - np.timedelta64(400, "D"))]
        rec = past[past.rec].tail(30)
        n = len(rec)
        fut = c[(cd > ko) & (cd <= ko + np.timedelta64(5, "D")) & (c.competition_id != "GB1").to_numpy()]
        gi, u = {g: i for i, g in enumerate(rec.game_id)}, {p: i for i, p in enumerate(x.player_id) if p == p}
        q = LG.get(club, none)
        q = q[q.game_id.isin(gi) & q.player_id.isin(u)]
        S, M = np.zeros((len(x), n)), np.zeros((len(x), n))
        B, r, k = np.zeros((len(x), n)), q.player_id.map(u).to_numpy(int), q.game_id.map(gi).to_numpy(int)
        S[r, k], B[r, k], M[r, k] = q.st, 1, q.mp
        o = pd.DataFrame(index=x.index)
        isl, rd = (rec.competition_id == "GB1").to_numpy(), rec.date.to_numpy()
        for hl in (2, 5, 12):
            w = .5 ** (np.arange(n)[::-1] / hl)
            o[f"t_st{hl}"], o[f"t_sq{hl}"] = (S @ w / (w.sum() + .3), B @ w / (w.sum() + .3)) if n else (0., 0.)
        for j in (1, 2, 3):
            for nm, Z in (("st", S), ("sq", B), ("mp", M)):
                o[f"t_{nm}_l{j}"] = Z[:, -j] if n >= j else np.nan
        o["t_ngame"] = n
        lp, ln = np.flatnonzero(isl), np.flatnonzero(~isl)
        o["t_sq_pl1"] = B[:, lp[-1]] if len(lp) else np.nan
        o["t_sq_pl2"] = B[:, lp[-2]] if len(lp) > 1 else np.nan
        mid = len(ln) > 0 and (len(lp) == 0 or ln[-1] > lp[-1])
        o["t_mid"] = float(mid)
        for nm, Z in (("st", S), ("sq", B), ("mp", M)):
            o[f"t_mid_{nm}"] = Z[:, ln[-1]] if mid else np.nan
        o["t_out_run"] = np.array([n if not b.any() else n - 1 - np.flatnonzero(b)[-1] for b in B]) if n else np.zeros(len(x))
        age = (dl - rd) / D1 if n else np.zeros(0)
        for z in (5, 9, 16, 30):
            o[f"t_mp{z}"] = M[:, age <= z].sum(1) if n else 0.
        o["t_club_n9"] = float((((dl - past.date.to_numpy()) / D1) <= 9).sum())
        o["t_next_cup"], o["t_next_eur"] = float(len(fut)), float(fut.competition_id.isin(["CL", "EL", "UCOL"]).sum())
        o["t_rest"] = (ko - past.date.to_numpy()[-1]) / D1 if len(past) else np.nan
        rows = []
        bd = x.birth_date if "birth_date" in x else [None] * len(x)
        for p, pos, b in zip(x.player_id, x.position, bd):
            row, z = [np.nan] * 7 + [None, None], PL.get(p)
            if z is not None:
                i = np.searchsorted(z[0], dl)
                if i:
                    a0 = max(0, i - 12)
                    w = .5 ** (np.arange(i - a0)[::-1] / 4)
                    row[0], row[1] = (z[1][a0:i] * w).sum() / w.sum(), min((dl - z[0][i - 1]) / D1, 400)
                    mp = np.flatnonzero(z[2][a0:i] > 0)
                    row[2] = (dl - z[0][a0 + mp[-1]]) / D1 if len(mp) else 400
                    row[3] = (z[3][max(0, i - 40):i] == club).sum()
                i = np.searchsorted(z[0], july)
                for e, y in ((7, z[4]), (8, z[5])):
                    y = pd.Series(y[max(0, i - 15):i], dtype=object).dropna()
                    row[e] = y.mode()[0] if len(y) else None
            v = VL.get(p)
            if v is not None:
                i = np.searchsorted(v[0], july)
                if i:
                    row[4], i2 = v[1][i - 1], np.searchsorted(v[0], july - np.timedelta64(365, "D"))
                    row[5] = np.log(v[1][i - 1] / v[1][i2 - 1]) if i2 and v[1][i2 - 1] > 0 and v[1][i - 1] > 0 else np.nan
            if p in dob.index and pd.notna(dob[p]):
                b = dob[p]
            if b is not None and pd.notna(b):
                row[6] = (dl - np.datetime64(pd.Timestamp(b))) / D1 / 365.25
            if row[7] is None and p in psub.index and isinstance(psub[p], str):
                row[7], row[8] = psub[p], pside[p]
            if row[7] is None:
                row[7] = row[8] = FALLBACK[pos]
            rows.append(row)
        o = o.join(pd.DataFrame(rows, index=x.index, columns=["t_own_st", "t_own_last", "t_own_played", "t_n_club", "mv", "t_dmv", "t_age", "fp", "sp"]))
        mv = o.mv.astype(float)
        o["t_lmv"] = np.log1p(mv / 1e5)
        for g_ in ("fp", "sp"):
            y, act = o[g_], (o.t_sq5 > .15) | (o.t_own_last < 40) & (o.t_n_club > 0)
            o[f"t_rk_{g_}"] = o.t_st5.groupby(y).rank(ascending=False, method="average")
            o[f"t_sum_{g_}"] = o.t_st5.groupby(y).transform("sum") - o.t_st5
            o[f"t_mvr_{g_}"] = mv.where(act).groupby(y).rank(ascending=False)
            o[f"t_nact_{g_}"] = act.astype(float).groupby(y).transform("sum")
        o["t_mvshare"] = mv / mv.nlargest(18).mean() if mv.notna().any() else np.nan
        out.append(o)
    o = pd.concat(out).loc[d.index]
    o["t_known"] = d.player_id.isin(list(PL)).astype(float)
    return pd.concat([d[KEY + ["round"]], o], axis=1)


def master_rows(first="2016-17"):
    m = pd.read_parquet(DATA / "analysis" / "master.parquet", columns=KEY + ["code", "position", "was_home", "round", "deadline", "kickoff_time", "minutes", "started"])
    m = m[m.position.isin(list(FALLBACK)) & (m.season >= first) & (m.season < "2026-27")].copy()
    fx = pd.read_parquet(RES / "tm_fixture_xw.parquet")[["season", "fixture", "home_club_id", "away_club_id", "date"]]
    m = m.merge(fx, on=["season", "fixture"])
    h = m.was_home.astype(bool)
    m["club"] = np.where(h, m.home_club_id, m.away_club_id)
    m["was_home"] = h
    for c in ("deadline", "kickoff_time"):
        m[c] = pd.to_datetime(m[c], utc=True).dt.tz_localize(None)
    return m


def train(season):
    a, g, v, p = load_base()
    d = master_rows()
    d = d[d.season == season].reset_index(drop=True)
    xw = pd.read_parquet(OUT / "squad_codes.parquet").set_index("code").player_id
    d["player_id"] = d.code.map(xw)
    features(d, a, g, v, p).to_parquet(OUT / f"squad_train_{season}.parquet", index=False)


def rebuild(season="2025-26"):
    """The live path for a finished season: dataset cut at 1 July, then FPL league rows and Core-Insights cup rows."""
    import core_insights as CI
    a, g, v, p = load_base(pd.Timestamp(f"{season[:4]}-07-01"))
    d = master_rows()
    d = d[d.season == season].reset_index(drop=True)
    xw = pd.read_parquet(OUT / "squad_codes.parquet").set_index("code").player_id
    d["player_id"] = d.code.map(xw).fillna(d.code + SYN).astype("int64")
    tx = pd.read_csv(DATA / "crosswalk" / "team_crosswalk.csv")
    club = pd.read_parquet(OUT / "squad_clubs.parquet").set_index("team").club
    by_id = tx[tx.season == season].set_index("fpl_team_id").us_team.map(club)
    sha = CI.git("rev-parse", "origin/HEAD").strip()
    T = CI.csv(sha, f"data/{season[:4]}-{int(season[:4]) + 1}/teams.csv").set_index("code").id
    a2, g2 = assemble(season, d.assign(opp=0), T.map(by_id).to_dict(), dict(zip(d.element, d.player_id)), sha)
    lgm = d.drop_duplicates("fixture")[["fixture", "date", "home_club_id", "away_club_id"]]
    lgm = lgm.assign(game_id=-lgm.fixture, competition_id="GB1").drop(columns="fixture")
    x = features(d, pd.concat([a, a2], ignore_index=True), pd.concat([g, g2, lgm], ignore_index=True), v, p)
    x.to_parquet(OUT / f"squad_rebuild_{season}.parquet", index=False)


def assemble(season, league, code_club, ids, sha=None):
    """Appearances of the season (league rows given, cups fetched) and its cup games."""
    lg0 = league[league.minutes > 0]
    M, P, _, lg = live_matches(season, lg0, sha)
    app, g = cups(M, P, code_club, lg, ids)
    L = lg[["game_id", "player_id", "club", "date", "competition_id", "st", "mp"]].rename(columns={"club": "club_id"})
    return pd.concat([L, app], ignore_index=True).assign(position=None), g


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else ""
    {"base": base, "train": lambda: train(sys.argv[2]), "rebuild": rebuild}.get(cmd, lambda: print(__doc__))()
