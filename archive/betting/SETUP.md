# Paper-trade recorder — setup

Captures the Betfair back/lay ladder for anytime-goalscorer markets in the
last ~12 minutes before kickoff. Read-only: the only API calls are
`listMarketCatalogue` and `listMarketBook`. It places no bets.

## 1. Betfair app key

Get one at https://developer.betfair.com (Betfair's developer portal).
Two kinds exist:
  - **Delayed key** — free, data delayed. Check the current delay; if it is
    only a few seconds it is fine for this, since we are measuring the size
    of the back/lay spread, not sniping a price.
  - **Live key** — a one-off fee. Exact, no delay.
Start with the delayed key. If the delay turns out to be minutes rather than
seconds, the spread measurements are still directionally useful but the
timing is not exact — worth checking before drawing firm conclusions.

## 2. Credentials file

    printf 'BF_USER=your_username\nBF_PASS=your_password\nBF_APPKEY=your_app_key\n' > ~/.betfair_creds
    chmod 600 ~/.betfair_creds

The script reads this and sends it only to Betfair's own login endpoint.
Nothing else reads it; it is never staged, copied or transmitted elsewhere.

## 3. Check it works

    cd ~/Downloads/betfair_paper
    python3 bf_paper_recorder.py --dry-run      # no network, checks wiring
    python3 bf_paper_recorder.py --window 600   # real call, wide window

The second one logs in and lists any scorer market kicking off in the next
10 hours. If it prints markets, you are done. If it prints "no TO_SCORE
markets", try it closer to a matchday.

## 4. Schedule it

    cp com.oscarfraley.bfpaper.plist ~/Library/LaunchAgents/
    launchctl load ~/Library/LaunchAgents/com.oscarfraley.bfpaper.plist

Runs every 5 minutes. On a day with no football it exits in under a second.
Output: `~/Downloads/betfair_paper/data/capture_YYYYMM.jsonl`
Log:    `~/Downloads/betfair_paper/recorder.log`

To stop:

    launchctl unload ~/Library/LaunchAgents/com.oscarfraley.bfpaper.plist

## What it records

One JSON line per market per capture, containing every runner's full
`availableToBack` / `availableToLay` ladder plus last traded price and
matched volume. No filtering by league or player — that happens offline, so
a name or competition mismatch can never silently lose data.

## Important

Your Mac must be awake and online at kickoff times or you miss those
observations. Missed captures are not biased (kickoffs do not correlate with
your laptop being shut), just lost volume.
