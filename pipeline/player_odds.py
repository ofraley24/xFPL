"""Bookmakers' anytime-scorer and assist prices for the forecast's next gameweek, as chances, for the site's Player props page.

  player_odds.py --forecast <forecast.json> --out <player_odds.json>          asks The Odds API (up to 20 credits: 2 markets x 10 matches)
  player_odds.py ... --saved <folder>                                         uses saved responses (the newest of each match), asks nothing
  player_odds.py ... --gw 18                                                  a later gameweek of the forecast's fixture list

Every response is kept in data/raw/odds_api/player; analysis/113_odds_record.py scores them after the gameweek.

Display only: no model reads this (the prices added nothing, docs/OUTSIDE_DATA_RESULTS.md). save_odds.py saves the raw prices on a schedule; this script is not scheduled.
The output holds chances only, never a bookmaker's name or price. A chance is for a player who STARTS.

Why a start: a bet stands if the player only comes on, but the prices barely allow for it. Against prices scaled to the average, players
who started scored about 1.2-1.3 times as often whether they were regulars or not, and substitutes less than half as often (2024-25, 2025-26).

Margin: each price is an implied goal rate, lr = log(-log(1 - 1/price)). Books are put on one scale (OFFSET), averaged, and
chance = 1 - exp(-exp(a + b lr)), with a and b fitted on outfield starters of 2024-25 and 2025-26 (13,786 scorer and 13,019 assist
player-matches; prices 24 h before the deadline). Expected against actual by eighth of the price range: within 1.2 percentage points.
Left in: starters who are often taken off scored 0.89 of the expected, those rarely taken off 1.15.

"Super Sub" (the bet passes to the replacement): FanDuel announced it in June 2026, after the seasons fitted here, so no correction for it
has been fitted. Its GW17 2026-27 scorer prices were not longer or shorter in the way the feature would suggest. Assists rest on FanDuel alone.
"""
import argparse, json, math, re, sys, time, unicodedata, urllib.error, urllib.parse, urllib.request
from collections import defaultdict
from datetime import datetime, timezone
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
API, SPORT = "https://api.the-odds-api.com/v4", "soccer_epl"
MARKETS = {"player_goal_scorer_anytime": "g", "player_assists": "a"}
FIT = {"g": (-0.105, 1.218), "a": (-0.257, 1.064)}
OFFSET = {"g": {"betmgm": -0.011, "betrivers": 0.048, "bovada": 0.074, "draftkings": -0.108, "fanduel": -0.010, "mybookieag": 0.092},
          "a": {"betonlineag": 0.003, "betrivers": 0.034, "bovada": -0.070, "draftkings": -0.010, "fanduel": 0.016}}
KEEP = 100     # credits left alone for the v3 and v4 runs, which need the match odds more than the site needs these

LETTERS = str.maketrans({"ø": "o", "Ø": "O", "ł": "l", "Ł": "L", "đ": "d", "Đ": "D", "ð": "d", "ß": "ss", "æ": "ae", "Æ": "Ae", "ı": "i", "þ": "th", "Þ": "Th"})
ALIAS = {"lucas paqueta": "paqueta", "carlos casemiro": "casemiro", "eli junior kroupi": "kroupi jr", "fernando lopez gonzalez": "fer lopez",
         "yeremi pino": "yeremy", "rodri": "rodrigo", "toluwalase emmanuel arokodare": "tolu", "matheus luiz nunes": "matheus n"}     # listing -> FPL name


def plain(s):
    s = unicodedata.normalize("NFKD", str(s).translate(LETTERS)).encode("ascii", "ignore").decode().lower().replace("'", "")
    return " ".join(re.sub(r"[^a-z ]", " ", s).split())


def similar(listed, full, web):
    if web and ALIAS.get(listed, listed) in (web, web.split()[-1]):
        return 1.5
    a, w = set(listed.split()), set(web.split())
    return 0.55 * len(a & set(full.split())) / max(len(a), 1) + 0.35 * SequenceMatcher(None, listed, full).ratio() + (0.35 if w and w <= a else 0)


def key():
    for line in (ROOT / ".env").read_text(encoding="utf-8-sig").splitlines():
        if line.strip().startswith(("ODDS_API_KEY=", "ODDS_API=")):
            return line.split("=", 1)[1].strip().strip("'\"")
    raise SystemExit("no ODDS_API_KEY in .env")


def ask(path, k, **q):
    """(answer, credits left). Never prints the key."""
    for i in range(4):
        try:
            with urllib.request.urlopen(f"{API}{path}?" + urllib.parse.urlencode({**q, "apiKey": k}), timeout=60) as r:
                return json.loads(r.read()), int(float(r.headers.get("x-requests-remaining", 0)))
        except urllib.error.HTTPError as e:
            if e.code != 429:
                raise SystemExit(f"The Odds API: HTTP {e.code}") from None
        except (urllib.error.URLError, TimeoutError):
            pass
        time.sleep(2 + 3 * i)
    raise SystemExit("The Odds API: no answer")


def words(s):
    return s.lower().replace(" and ", " ").replace("&", " ").split()


CLUB = {"man city": "manchester city", "man utd": "manchester united", "spurs": "tottenham", "nott'm forest": "nottingham"}


def same_club(fpl, listed):
    w = words(CLUB.get(fpl.lower(), fpl))
    return words(listed)[:len(w)] == w


def when(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def squad(fc, f):
    return [(p["id"], plain(p["full_name"]), plain(re.sub(r"^[A-Z]\.", "", p["name"]))) for p in fc["players"] if p["team"] in (f["home"], f["away"])]


def chances(e, players):
    """One match's response -> ({player id: {g, a}}, names listed, names not matched, price times)."""
    rates, stamps, lost, best, seen = defaultdict(lambda: defaultdict(list)), [], [], {}, 0
    for b in e["bookmakers"]:
        for m in b["markets"]:
            c = MARKETS.get(m["key"])
            for x in m["outcomes"] if c else []:
                if x["price"] > 1 and x.get("description") and (x["name"] == "Yes" if c == "g" else x["name"] == "Over" and x.get("point") == 0.5):
                    rates[plain(x["description"])][c].append(math.log(-math.log1p(-min(1 / x["price"], 0.95))) - OFFSET[c].get(b["key"], 0)); stamps.append(m["last_update"])
    for n, r in rates.items():
        if re.search("no goal|own goal|no scorer", n):
            continue
        seen += 1; s = sorted(((similar(n, full, web), pid) for pid, full, web in players), reverse=True)
        if s[0][0] < 0.75 or s[0][0] - s[1][0] <= 0.05:
            lost.append(n); continue
        if s[0][0] > best.get(s[0][1], (0,))[0]:
            best[s[0][1]] = (s[0][0], r)
    return ({pid: {c: round(1 - math.exp(-math.exp(FIT[c][0] + FIT[c][1] * sum(v) / len(v))), 3) for c, v in r.items()} for pid, (_, r) in best.items()},
            seen, lost, stamps)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--forecast", required=True); ap.add_argument("--out", required=True); ap.add_argument("--saved"); ap.add_argument("--gw", type=int)
    o = ap.parse_args(); fc = json.loads(Path(o.forecast).read_text(encoding="utf8")); gw = o.gw or fc["deadline_gw"]
    names = {t["id"]: t["name"] for t in fc["teams"]}; fixtures = [f for f in fc["fixtures"] if f["gw"] == gw]
    now = datetime.now(timezone.utc)
    find = lambda f, evs: next((e for e in evs if same_club(names[f["home"]], e["home_team"]) and same_club(names[f["away"]], e["away_team"])
                                and abs((when(e["commence_time"]) - when(f["kickoff"])).total_seconds()) < 36 * 3600), None)
    got = {}
    if o.saved:
        evs = [e for p in sorted(Path(o.saved).glob("*.json"), reverse=True) for e in [json.loads(p.read_text(encoding="utf8"))] if isinstance(e, dict) and "bookmakers" in e]
        got = {f["id"]: find(f, evs) for f in fixtures}
    else:
        k = key(); evs, left = ask(f"/sports/{SPORT}/events", k); keep = ROOT / "data/raw/odds_api/player"; keep.mkdir(parents=True, exist_ok=True)
        for f in fixtures:
            e = find(f, evs)
            if not e or when(e["commence_time"]) <= now:      # never in-play prices
                continue
            if left < KEEP:
                print(f"stopping: {left} credits left"); break
            got[f["id"]], left = ask(f"/sports/{SPORT}/events/{e['id']}/odds", k, regions="us", markets=",".join(MARKETS), oddsFormat="decimal")
            (keep / f"{now:%Y%m%dT%H%M%SZ}_{f['id']}.json").write_text(json.dumps(got[f["id"]]), encoding="utf8")
        print("credits left", left)
    out, seen, lost, stamps = {}, 0, [], []
    for f in fixtures:
        e = got.get(f["id"])
        if not e:
            print("no prices:", names[f["home"]], "v", names[f["away"]]); continue
        v, n, bad, t = chances(e, squad(fc, f)); seen += n; lost += bad; stamps += t
        out.update({f"{pid}:{f['id']}": c for pid, c in v.items()})
    print(f"GW{gw}: {len(out)} players priced, {len(lost)} of {seen} listings unmatched: {lost}")
    if not out:
        raise SystemExit("nothing written")
    p = Path(o.out); t = p.with_suffix(".tmp"); t.write_text(json.dumps({"gw": gw, "as_of": max(stamps), "players": out}, separators=(",", ":")), encoding="utf8"); t.replace(p)


if __name__ == "__main__":
    sys.exit(main())
