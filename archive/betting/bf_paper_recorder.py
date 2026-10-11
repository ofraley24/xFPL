#!/usr/bin/env python3
"""
Betfair paper-trade recorder — captures the ORDER BOOK for anytime-goalscorer
markets shortly before kickoff.

This exists to answer the one question six seasons of historical data could
not: the archive stored only last-traded price, so we know a trade happened
at a price but not that you could have been matched there. This records
availableToBack / availableToLay ladders, which is exactly the missing piece.

DESIGN NOTE. The only thing that must happen in real time is the price
capture. Who was on the bench, whether he scored, and the resulting P&L are
all reconstructed offline afterwards. So this script is deliberately dumb and
complete: it captures every runner in every qualifying market and filters
nothing. That makes it far more robust than trying to make selection
decisions live.

IT PLACES NO BETS. The only Betfair endpoints used are listMarketCatalogue
and listMarketBook, both read-only. There is no reference anywhere to
placeOrders. This is a recorder, not a bot.

CREDENTIALS. Read from a file you create yourself; this script never
transmits them anywhere except Betfair's own login endpoint. Create it as:

    printf 'BF_USER=your_username\\nBF_PASS=your_password\\nBF_APPKEY=your_app_key\\n' \\
        > ~/.betfair_creds && chmod 600 ~/.betfair_creds

Usage:
    python3 bf_paper_recorder.py                 # normal run
    python3 bf_paper_recorder.py --dry-run       # no login, no network; checks wiring
    python3 bf_paper_recorder.py --window 60     # widen the capture window (minutes)
"""
import argparse
import json
import os
import ssl
import sys
import time
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone

LOGIN_URL = "https://identitysso.betfair.com/api/login"
API_URL = "https://api.betfair.com/exchange/betting/json-rpc/v1"
CREDS = os.environ.get("BF_CREDS", os.path.expanduser("~/.betfair_creds"))
OUTDIR = os.environ.get("BF_OUTDIR", os.path.expanduser("~/betfair_paper"))
TOKEN_FILE = os.path.join(OUTDIR, ".session_token")
TOKEN_MAX_AGE_S = 3 * 3600
DEFAULT_WINDOW_MIN = 12          # capture markets kicking off within this many minutes
MARKET_BATCH = 5                 # markets per listMarketBook call (EX_ALL_OFFERS is heavy)


def log(msg):
    print(f"{datetime.now(timezone.utc).isoformat(timespec='seconds')} {msg}", flush=True)


def load_creds():
    if not os.path.exists(CREDS):
        raise SystemExit(
            f"No credentials file at {CREDS}.\n"
            "Create it with:\n"
            "  printf 'BF_USER=u\\nBF_PASS=p\\nBF_APPKEY=k\\n' > ~/.betfair_creds\n"
            "  chmod 600 ~/.betfair_creds")
    mode = oct(os.stat(CREDS).st_mode)[-3:]
    if mode != "600":
        log(f"WARNING: {CREDS} has permissions {mode}; consider chmod 600")
    out = {}
    with open(CREDS) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip()
    for k in ("BF_USER", "BF_PASS", "BF_APPKEY"):
        if not out.get(k):
            raise SystemExit(f"{CREDS} is missing {k}")
    return out


def post(url, data, headers, timeout=20):
    body = data.encode() if isinstance(data, str) else json.dumps(data).encode()
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    ctx = ssl.create_default_context()
    with urllib.request.urlopen(req, timeout=timeout, context=ctx) as r:
        return json.loads(r.read().decode())


def login(creds):
    log("logging in to Betfair")
    res = post(LOGIN_URL,
               urllib.parse.urlencode({"username": creds["BF_USER"],
                                       "password": creds["BF_PASS"]}),
               {"X-Application": creds["BF_APPKEY"],
                "Content-Type": "application/x-www-form-urlencoded",
                "Accept": "application/json"})
    if res.get("status") != "SUCCESS":
        raise SystemExit(f"login failed: {res.get('status')} / {res.get('error')}")
    os.makedirs(OUTDIR, exist_ok=True)
    with open(TOKEN_FILE, "w") as f:
        f.write(res["token"])
    os.chmod(TOKEN_FILE, 0o600)
    return res["token"]


def get_token(creds):
    if os.path.exists(TOKEN_FILE):
        age = time.time() - os.stat(TOKEN_FILE).st_mtime
        if age < TOKEN_MAX_AGE_S:
            return open(TOKEN_FILE).read().strip()
    return login(creds)


def rpc(method, params, creds, token, retry=True):
    payload = [{"jsonrpc": "2.0", "method": f"SportsAPING/v1.0/{method}",
                "params": params, "id": 1}]
    res = post(API_URL, payload,
               {"X-Application": creds["BF_APPKEY"], "X-Authentication": token,
                "Content-Type": "application/json", "Accept": "application/json"})
    row = res[0] if isinstance(res, list) else res
    if "error" in row:
        detail = json.dumps(row["error"])[:300]
        if retry and "INVALID_SESSION" in detail:
            log("session expired, re-logging in")
            return rpc(method, params, creds, login(creds), retry=False), None
        raise SystemExit(f"{method} failed: {detail}")
    return row["result"], token


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--window", type=int, default=DEFAULT_WINDOW_MIN)
    args = ap.parse_args()

    os.makedirs(OUTDIR, exist_ok=True)
    outfile = os.path.join(OUTDIR, f"capture_{datetime.now(timezone.utc):%Y%m}.jsonl")

    if args.dry_run:
        log("DRY RUN — no login, no network calls")
        log(f"  creds file expected at : {CREDS} ({'present' if os.path.exists(CREDS) else 'MISSING'})")
        log(f"  output directory       : {OUTDIR} (writable: {os.access(OUTDIR, os.W_OK)})")
        log(f"  would append to        : {outfile}")
        log(f"  capture window         : kickoff within {args.window} min")
        probe = {"_dry_run": True, "ts": datetime.now(timezone.utc).isoformat()}
        with open(outfile, "a") as f:
            f.write(json.dumps(probe) + "\n")
        log("  wrote a dry-run probe line — wiring OK")
        return

    creds = load_creds()
    token = get_token(creds)

    now = datetime.now(timezone.utc)
    hi = now + timedelta(minutes=args.window)
    cat, token = rpc("listMarketCatalogue", {
        "filter": {"eventTypeIds": ["1"], "marketTypeCodes": ["TO_SCORE"],
                   "marketStartTime": {"from": now.isoformat().replace("+00:00", "Z"),
                                       "to": hi.isoformat().replace("+00:00", "Z")}},
        "marketProjection": ["COMPETITION", "EVENT", "MARKET_START_TIME",
                             "RUNNER_DESCRIPTION"],
        "maxResults": 100, "sort": "FIRST_TO_START"}, creds, token)

    if not cat:
        log(f"no TO_SCORE markets kicking off in the next {args.window} min — nothing to do")
        return
    log(f"{len(cat)} market(s) in window")

    # capture the full ladder; filter by league OFFLINE so a competition-name
    # mismatch can never silently lose data
    n_written = 0
    for i in range(0, len(cat), MARKET_BATCH):
        chunk = cat[i:i + MARKET_BATCH]
        ids = [m["marketId"] for m in chunk]
        books, token = rpc("listMarketBook", {
            "marketIds": ids,
            "priceProjection": {"priceData": ["EX_ALL_OFFERS", "EX_TRADED"],
                                "virtualise": True},
            "orderProjection": "ALL"}, creds, token)
        by_id = {b["marketId"]: b for b in books}
        captured_at = datetime.now(timezone.utc)
        for m in chunk:
            b = by_id.get(m["marketId"])
            if not b:
                continue
            ko = m.get("marketStartTime")
            mins_to_ko = None
            if ko:
                kt = datetime.fromisoformat(ko.replace("Z", "+00:00"))
                mins_to_ko = round((kt - captured_at).total_seconds() / 60.0, 2)
            names = {r["selectionId"]: r.get("runnerName") for r in m.get("runners", [])}
            rec = {
                "captured_at": captured_at.isoformat(),
                "market_id": m["marketId"],
                "competition": (m.get("competition") or {}).get("name"),
                "event": (m.get("event") or {}).get("name"),
                "kickoff": ko,
                "minutes_to_kickoff": mins_to_ko,
                "market_status": b.get("status"),
                "inplay": b.get("inplay"),
                "total_matched": b.get("totalMatched"),
                "runners": [],
            }
            for r in b.get("runners", []):
                ex = r.get("ex") or {}
                rec["runners"].append({
                    "selection_id": r.get("selectionId"),
                    "name": names.get(r.get("selectionId")),
                    "status": r.get("status"),
                    "last_traded": r.get("lastPriceTraded"),
                    "total_matched": r.get("totalMatched"),
                    # THE POINT OF THE WHOLE EXERCISE: what you could actually get
                    "available_to_back": ex.get("availableToBack", []),
                    "available_to_lay": ex.get("availableToLay", []),
                })
            with open(outfile, "a") as f:
                f.write(json.dumps(rec) + "\n")
            n_written += 1
            log(f"  captured {rec['event']} ({rec['competition']}) "
                f"T-{mins_to_ko}min, {len(rec['runners'])} runners")
        time.sleep(1.0)   # be polite to the API

    log(f"wrote {n_written} market snapshot(s) -> {outfile}")


if __name__ == "__main__":
    main()
