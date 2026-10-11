"""
Context features for the 'do favourites bottle it' investigation.

Source: football-data.co.uk results + odds for EPL, La Liga, Bundesliga,
Serie A, Ligue 1, all seasons. Kick-off times: Understat (UTC, 2014/15+), else
football-data Time (UK local, 2019/20+). Everything below is computed from
information available before kick-off (league results with an earlier kick-off
only).

Output: context.pkl, one row per match with
  table state for both sides (points, position, gaps, games remaining),
  scheduling/scrutiny (local day/hour, prime-time slot, solo slot, plays last
  in round), races (title / top-4 / relegation), rival results earlier in the
  round, form vs market expectation, Pinnacle open/close devigged.
"""
import numpy as np, pandas as pd, warnings
from zoneinfo import ZoneInfo
warnings.filterwarnings("ignore")

DIV = {"E0": "EPL", "SP1": "La_liga", "D1": "Bundesliga", "I1": "Serie_A", "F1": "Ligue_1"}
TZ = {"E0": "Europe/London", "SP1": "Europe/Madrid", "D1": "Europe/Berlin", "I1": "Europe/Rome", "F1": "Europe/Paris"}

a = pd.read_pickle("fd_all.pkl")
a = a[a.Div.isin(DIV)].copy()
a["FTHG"] = pd.to_numeric(a.FTHG, errors="coerce"); a["FTAG"] = pd.to_numeric(a.FTAG, errors="coerce")
a = a[a.FTHG.notna() & a.FTAG.notna()].reset_index(drop=True)

# ---- kick-off time in UTC
link = pd.read_pickle("fd_matched.pkl")[["Div", "Date", "HomeTeam", "date"]].rename(columns={"date": "us_dt"})
link["us_dt"] = pd.to_datetime(link.us_dt)
a = a.merge(link.drop_duplicates(["Div", "Date", "HomeTeam"]), on=["Div", "Date", "HomeTeam"], how="left")
ko = a.us_dt.dt.tz_localize("UTC")
has_fd_time = a.Time.notna() & a.us_dt.isna()
fd_local = pd.to_datetime(a.date.dt.strftime("%Y-%m-%d") + " " + a.Time.fillna("15:00"), errors="coerce")
fd_utc = fd_local.dt.tz_localize("Europe/London", ambiguous="NaT", nonexistent="NaT").dt.tz_convert("UTC")
ko = ko.where(a.us_dt.notna(), fd_utc.where(has_fd_time))
a["time_known"] = ko.notna()
# unknown time: noon UTC on the date (ordering within the day then unknown -> treated as simultaneous below)
a["ko"] = ko.fillna(pd.to_datetime(a.date.dt.strftime("%Y-%m-%d") + " 12:00").dt.tz_localize("UTC"))
loc = [k.tz_convert(TZ[d]) for k, d in zip(a.ko, a.Div)]
a["loc_hour"] = [x.hour + x.minute / 60 for x in loc]
a["loc_dow"] = [x.dayofweek for x in loc]
a = a.sort_values(["Div", "season_code", "ko", "HomeTeam"]).reset_index(drop=True)

# ---- market: Pinnacle close and open, devigged
def devig(cols):
    q = 1 / a[cols].apply(pd.to_numeric, errors="coerce").values
    s = q.sum(1, keepdims=True)
    p = q / s
    p[~np.isfinite(p).all(1)] = np.nan
    return p, s.ravel()
pc, ovc = devig(["PSCH", "PSCD", "PSCA"])
po, _ = devig(["PSH", "PSD", "PSA"])
pb, _ = devig(["B365H", "B365D", "B365A"])
for k, n in enumerate("HDA"):
    a[f"pc{n}"], a[f"po{n}"], a[f"pb{n}"] = pc[:, k], po[:, k], pb[:, k]
a["ov_close"] = ovc

# ---- walk through each league-season
feat = {}
for (div, sc), g in a.groupby(["Div", "season_code"], sort=False):
    teams = sorted(set(g.HomeTeam) | set(g.AwayTeam))
    nT = len(teams)
    ngames = 2 * (nT - 1)
    rel_line = nT - 3  # position index (0-based) of first relegation place; 18th of 20, 16th of 18
    st = {t: dict(P=0, W=0, D=0, L=0, GF=0, GA=0, Pts=0, last_ko=None, last_res=None,
                  exp_pts=[], act_pts=[], last_fav_drop=0) for t in teams}
    rows = g.to_dict("records")
    idx = g.index.to_list()
    kos = g.ko.values
    known = g.time_known.values
    # round number for each match: games played by the two sides + 1 (approx.)
    for i, (ix, r) in enumerate(zip(idx, rows)):
        h, aw = r["HomeTeam"], r["AwayTeam"]
        # table before kick-off: only matches with strictly earlier kick-off are already applied,
        # because we process in kick-off order and apply results after all same-time matches.
        tab = sorted(teams, key=lambda t: (-st[t]["Pts"], -(st[t]["GF"] - st[t]["GA"]), -st[t]["GF"], t))
        pos = {t: k for k, t in enumerate(tab)}
        pts_sorted = [st[t]["Pts"] for t in tab]
        leader, second = pts_sorted[0], pts_sorted[1]
        fourth = pts_sorted[3]
        fifth = pts_sorted[4]
        safe_pts = pts_sorted[rel_line - 1]   # last safe place
        rel_pts = pts_sorted[rel_line]        # first relegation place
        f = {}
        for side, t, o in (("h", h, aw), ("a", aw, h)):
            s = st[t]
            rem = ngames - s["P"]
            f[f"{side}_P"] = s["P"]; f[f"{side}_rem"] = rem
            f[f"{side}_pts"] = s["Pts"]; f[f"{side}_pos"] = pos[t] + 1
            f[f"{side}_ppg"] = s["Pts"] / s["P"] if s["P"] else np.nan
            f[f"{side}_gap_lead"] = leader - s["Pts"] if pos[t] > 0 else -(s["Pts"] - second)  # negative = leading margin
            f[f"{side}_gap_top4"] = fourth - s["Pts"] if pos[t] > 3 else -(s["Pts"] - fifth)
            f[f"{side}_gap_rel"] = s["Pts"] - rel_pts if pos[t] < rel_line else -(safe_pts - s["Pts"])
            f[f"{side}_title_race"] = int(s["P"] >= 10 and abs(f[f"{side}_gap_lead"]) <= 6 and pos[t] <= 2)
            f[f"{side}_top4_race"] = int(s["P"] >= 10 and abs(f[f"{side}_gap_top4"]) <= 3)
            f[f"{side}_rel_fight"] = int(s["P"] >= 10 and f[f"{side}_gap_rel"] <= 3)
            # nothing to play for: can't catch 4th and can't be caught by relegation place
            f[f"{side}_dead"] = int(rem <= 8 and (fourth - s["Pts"]) > 3 * rem and (s["Pts"] - rel_pts) > 3 * rem)
            f[f"{side}_rest"] = (pd.Timestamp(r["ko"]) - s["last_ko"]).days if s["last_ko"] is not None else np.nan
            f[f"{side}_last_res"] = s["last_res"]  # 'W','D','L' in previous league match
            f[f"{side}_last_fav_drop"] = s["last_fav_drop"]  # previous match: was market favourite and failed to win
            ex, ac = s["exp_pts"][-5:], s["act_pts"][-5:]
            f[f"{side}_form_vs_mkt"] = (sum(ac) - sum(ex)) if len(ex) == 5 else np.nan
            # rivals' results since this team's previous match (kick-off strictly before now)
            near = [u for u in teams if u != t and u != o and abs(st[u]["Pts"] - s["Pts"]) <= 3 and min(pos[u], pos[t]) <= 5]
            won = dropped = 0
            for u in near:
                lk = st[u]["last_ko"]
                if lk is not None and (s["last_ko"] is None or lk > s["last_ko"]):
                    if st[u]["last_res"] == "W": won += 1
                    else: dropped += 1
            f[f"{side}_rivals_won_since"] = won
            f[f"{side}_rivals_dropped_since"] = dropped
            # leader / chaser specifics
            f[f"{side}_is_leader"] = int(pos[t] == 0 and s["P"] >= 10)
        # scheduling
        same = (kos == kos[i]) & known
        f["concurrent"] = int(same.sum() - 1) if known[i] else np.nan
        gp = max(st[h]["P"], st[aw]["P"])
        later = []
        for k in range(i + 1, len(rows)):
            if (kos[k] - kos[i]) / np.timedelta64(1, "h") > 96:
                break
            if kos[k] > kos[i] and max(st[rows[k]["HomeTeam"]]["P"], st[rows[k]["AwayTeam"]]["P"]) <= gp:
                later.append(k)
        f["plays_last_in_round"] = int(len(later) == 0) if known[i] else np.nan
        f["n_teams"] = nT
        feat[ix] = f
        # apply this result once every match at the same kick-off has been tabled
        nxt_same = i + 1 < len(rows) and kos[i + 1] == kos[i]
        pending = feat.setdefault("_pending", [])
        pending.append((r, ix))
        if not nxt_same:
            for rr, ixx in pending:
                hh, aa = rr["HomeTeam"], rr["AwayTeam"]
                gh, ga = int(rr["FTHG"]), int(rr["FTAG"])
                ph = rr["pcH"] if np.isfinite(rr["pcH"]) else rr["pbH"]
                pa = rr["pcA"] if np.isfinite(rr["pcA"]) else rr["pbA"]
                pd_ = rr["pcD"] if np.isfinite(rr["pcD"]) else rr["pbD"]
                for t, gf, gaa, pw, pl in ((hh, gh, ga, ph, pa), (aa, ga, gh, pa, ph)):
                    s = st[t]
                    s["P"] += 1; s["GF"] += gf; s["GA"] += gaa
                    res = "W" if gf > gaa else ("D" if gf == gaa else "L")
                    s["Pts"] += {"W": 3, "D": 1, "L": 0}[res]
                    s["last_res"] = res; s["last_ko"] = pd.Timestamp(rr["ko"])
                    if np.isfinite(pw) and np.isfinite(pd_):
                        s["exp_pts"].append(3 * pw + pd_); s["act_pts"].append({"W": 3, "D": 1, "L": 0}[res])
                        s["last_fav_drop"] = int(pw > pl and res != "W")
                    else:
                        s["last_fav_drop"] = 0
            feat["_pending"] = []
feat.pop("_pending", None)
F = pd.DataFrame.from_dict(feat, orient="index")
ctx = a.join(F)
ctx["league"] = ctx.Div.map(DIV)
ctx["season"] = ctx.date.dt.year + (ctx.date.dt.month >= 7) - 1  # season start year
ctx.to_pickle("context.pkl")
print(ctx.shape, ctx.season.min(), ctx.season.max())
print(ctx[["h_pos", "a_pos", "h_gap_lead", "h_title_race", "h_rivals_won_since", "concurrent", "plays_last_in_round"]].describe().T)
