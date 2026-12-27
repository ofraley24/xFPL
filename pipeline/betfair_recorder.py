"""Records Betfair exchange prices for Premier League matches from 70 minutes before kick-off until the match goes in-play.
Markets: anytime scorer (TO_SCORE), match odds, over/under 2.5 goals. Every 60 s: best 3 back and lay prices, last traded price, volume if the key gives it.
Research data only: nothing in the forecast pipeline reads it. READ-ONLY: it calls login, listMarketCatalogue and listMarketBook, and never places a bet.

Run by run_betfair_recorder.ps1, which decrypts the login saved by setup_betfair.ps1 and passes it in BF_USER, BF_PASS and BF_APPKEY.
  betfair_recorder.py          exit at once unless a match is near (no login); otherwise record until no match is near
  betfair_recorder.py --test   log in, list the coming Premier League scorer markets, read one; writes no data
Output: data/raw/betfair/live/YYYY-MM-DD.jsonl.gz (UTC date), one line per market and capture. Log: data/logs/betfair.log"""
import gzip, json, os, sys, time, urllib.error, urllib.parse, urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data/raw/betfair/live"
LOG = ROOT / "data/logs/betfair.log"
FIXTURES = ROOT / "data/raw/betfair/fixtures.json"
BLOCK = ROOT / "data/raw/betfair/LOGIN_REFUSED.txt"
LOGIN = "https://identitysso.betfair.com/api/login"
API = "https://api.betfair.com/exchange/betting/json-rpc/v1"
FPL = "https://fantasy.premierleague.com/api/fixtures/"
TYPES = ["TO_SCORE", "MATCH_ODDS", "OVER_UNDER_25"]
LEAD, LATE = timedelta(minutes=70), timedelta(minutes=20)   # start this early; allow a delayed kick-off this long
EVERY, BATCH = 60, 20                                       # seconds between captures; markets per call
MAX_RUN = 5 * 3600                                          # the task starts it again within 5 minutes


class LoginRefused(Exception): pass
class SessionExpired(Exception): pass


def now(): return datetime.now(timezone.utc)
def iso(t): return t.strftime("%Y-%m-%dT%H:%M:%SZ")
def parse(s): return datetime.fromisoformat(s.replace("Z", "+00:00"))


def log(m):
    LOG.parent.mkdir(parents=True, exist_ok=True)
    line = f"{iso(now())} {m}"
    print(line, flush=True)
    with open(LOG, "a", encoding="utf8") as f: f.write(line + "\n")


def http(url, body=None, headers=None):
    with urllib.request.urlopen(urllib.request.Request(url, data=body, headers=headers or {}), timeout=20) as r:
        return json.loads(r.read())


def kickoffs():
    """Kick-offs from FPL's public fixture list, cached for an hour. An old copy is used if FPL is down."""
    if not FIXTURES.exists() or time.time() - FIXTURES.stat().st_mtime > 3600:
        try:
            fx = [f["kickoff_time"] for f in http(FPL, headers={"User-Agent": "Mozilla/5.0"}) if f.get("kickoff_time")]
            FIXTURES.parent.mkdir(parents=True, exist_ok=True)
            tmp = FIXTURES.with_suffix(".tmp"); tmp.write_text(json.dumps(fx)); tmp.replace(FIXTURES)
        except (OSError, ValueError) as e:
            if not FIXTURES.exists(): raise
            log(f"fixture list not refreshed ({type(e).__name__}); using the cached one")
    return [parse(k) for k in json.loads(FIXTURES.read_text())]


def near(kos, t): return any(k - LEAD <= t <= k + LATE for k in kos)


class Betfair:
    def __init__(self, user, password, key): self.user, self.password, self.key, self.token = user, password, key, None

    def login(self):
        r = http(LOGIN, urllib.parse.urlencode({"username": self.user, "password": self.password}).encode(),
                 {"X-Application": self.key, "Accept": "application/json", "Content-Type": "application/x-www-form-urlencoded"})
        if r.get("status") != "SUCCESS": raise LoginRefused(f"{r.get('status')} {r.get('error')}")
        self.token = r["token"]

    def call(self, method, params):
        for attempt in (0, 1):
            if not self.token: self.login()
            r = http(API, json.dumps({"jsonrpc": "2.0", "method": f"SportsAPING/v1.0/{method}", "params": params, "id": 1}).encode(),
                     {"X-Application": self.key, "X-Authentication": self.token, "Content-Type": "application/json", "Accept": "application/json"})
            if "error" not in r: return r["result"]
            e = json.dumps(r["error"])[:300]
            if not any(c in e for c in ("INVALID_SESSION", "NO_SESSION")): raise RuntimeError(f"{method}: {e}")
            self.token = None
        raise SessionExpired(method)

    def markets(self, start, end, types=TYPES):
        c = self.call("listMarketCatalogue", {
            "filter": {"eventTypeIds": ["1"], "marketCountries": ["GB"], "marketTypeCodes": types, "marketStartTime": {"from": iso(start), "to": iso(end)}},
            "marketProjection": ["COMPETITION", "EVENT", "MARKET_START_TIME", "RUNNER_DESCRIPTION", "MARKET_DESCRIPTION"],
            "maxResults": 200, "sort": "FIRST_TO_START"})
        return [m for m in c if is_epl(m)], sorted({(m.get("competition") or {}).get("name") or "?" for m in c})

    def books(self, ids):
        out = []
        for i in range(0, len(ids), BATCH):
            out += self.call("listMarketBook", {"marketIds": ids[i:i + BATCH], "priceProjection": {"priceData": ["EX_BEST_OFFERS"], "virtualise": True}})
        return out


def is_epl(m): return ((m.get("competition") or {}).get("name") or "").strip().lower() in ("english premier league", "premier league")


def record(m, b, t):
    lad = lambda q: [[x["price"], x["size"]] for x in q or []]
    names = {r["selectionId"]: r.get("runnerName") for r in m.get("runners", [])}
    return {"t": t.isoformat(timespec="seconds"), "market": b["marketId"], "type": (m.get("description") or {}).get("marketType"),
            "event_id": m["event"]["id"], "event": m["event"]["name"], "ko": m["marketStartTime"],
            "min_to_ko": round((parse(m["marketStartTime"]) - t).total_seconds() / 60, 2),
            "status": b.get("status"), "inplay": b.get("inplay"), "delayed": b.get("isMarketDataDelayed"), "matched": b.get("totalMatched"),
            "runners": [{"id": r["selectionId"], "name": names.get(r["selectionId"]), "status": r.get("status"), "ltp": r.get("lastPriceTraded"),
                         "matched": r.get("totalMatched"), "back": lad((r.get("ex") or {}).get("availableToBack")),
                         "lay": lad((r.get("ex") or {}).get("availableToLay"))} for r in b.get("runners", [])]}


def write(rows, t):
    OUT.mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT / f"{t:%Y-%m-%d}.jsonl.gz", "at", encoding="utf8") as f:      # one gzip member per capture: a crash loses at most one
        f.write("".join(json.dumps(r, separators=(",", ":"), ensure_ascii=False) + "\n" for r in rows))


def capture(bf, cat, done):
    """One capture of every market not yet in-play or closed. Returns rows written."""
    ids = [i for i in cat if i not in done]
    if not ids: return 0
    books = bf.books(ids); t = now(); rows = [record(cat[b["marketId"]], b, t) for b in books if b["marketId"] in cat]
    write(rows, t)
    done |= {r["market"] for r in rows if r["inplay"] or r["status"] == "CLOSED"}
    return len(rows)


def run(bf):
    began, cat, done, listed, n, fails = time.time(), {}, set(), 0, 0, 0
    log("match near: recording")
    while near(kickoffs(), now()) and time.time() - began < MAX_RUN:
        tick = time.time()
        try:
            if tick - listed > 300:                                                  # new markets, moved kick-offs
                got, seen = bf.markets(now() - LATE, now() + LEAD); listed = tick
                new = [m for m in got if m["marketId"] not in cat]
                cat.update({m["marketId"]: m for m in got})
                for m in new: log(f"  {m['event']['name']}: {(m.get('description') or {}).get('marketType')}, {len(m.get('runners', []))} runners")
                if not cat: log(f"  no Premier League markets yet; competitions listed: {seen}")
            n += capture(bf, cat, done); fails = 0
        except LoginRefused: raise
        except (OSError, ValueError, RuntimeError, SessionExpired) as e:             # URLError and timeouts are OSErrors
            fails += 1
            if fails in (1, 5) or fails % 30 == 0: log(f"  capture failed ({fails} in a row): {type(e).__name__} {str(e)[:200]}")
        if cat and set(cat) <= done and not any(now() < k <= now() + LEAD for k in kickoffs()): break
        time.sleep(max(1, EVERY - (time.time() - tick)))
    log(f"finished: {n} market captures, {len(cat)} markets")


def test(bf):
    got, seen = bf.markets(now(), now() + timedelta(days=5), ["TO_SCORE"])
    print(f"Login OK. Premier League scorer markets in the next 5 days: {len(got)}" + ("" if got else f" (competitions listed: {seen})"))
    for m in got[:12]: print("  ", m["marketStartTime"][:16], m["event"]["name"], len(m.get("runners", [])), "runners")
    if got:
        r = record(got[0], bf.books([got[0]["marketId"]])[0], now())
        priced = [x for x in r["runners"] if x["back"] and x["lay"]]
        print(f"First market: delayed data {r['delayed']}, matched volume {r['matched']}, {len(priced)} runners with both a back and a lay price")


def main():
    testing = "--test" in sys.argv
    if not testing and not near(kickoffs(), now()): return 0
    v = [os.environ.get(k) for k in ("BF_USER", "BF_PASS", "BF_APPKEY")]
    if not all(v): log("match near, but no Betfair login is saved: run pipeline\\setup_betfair.ps1"); return 2
    if BLOCK.exists() and not testing: return 3                                      # never retry a refused login by itself: it could lock the account
    bf = Betfair(*v)
    try: test(bf) if testing else run(bf)
    except LoginRefused as e:
        BLOCK.write_text(f"{iso(now())} {e}\n"); log(f"LOGIN REFUSED: {e}. Recording is off until setup_betfair.ps1 is run again."); return 3
    if testing: BLOCK.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    try: sys.exit(main())
    except Exception as e:
        log(f"FAILED: {type(e).__name__} {str(e)[:300]}"); sys.exit(1)
