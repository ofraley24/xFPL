# Elite ownership: top 10k and top 100k

`pipeline/12_fetch_elite_ownership.py` measures what the best FPL managers own, start and captain, and their
effective ownership (EO), for the gameweek whose deadline passed last. It is the input for later rank-aware
(risk/reward) transfer and captaincy advice, which will combine EO with the points distributions per player.
Step 7 of `pipeline/weekly_refresh.py` runs it after the forecast; it can never fail the refresh.

## Data

Public endpoints only, no login: overall league standings
(`/api/leagues-classic/314/standings/?page_standings=N`, 50 managers a page) and each manager's picks for the
gameweek (`/api/entry/{id}/event/{gw}/picks/`: 15 players with position, captain, vice-captain, active chip).
One worker, a request at most every 0.2 s (~5 a second, ~4.5 in practice), backoff on 429/5xx (Retry-After,
else 5 s doubling to 5 min). Every response is cached under `data/raw/fpl_elite/<season>/gw<NN>/`
(standings.jsonl, picks.jsonl; gitignored), so an interrupted or time-capped run resumes where it stopped, and
a rerun for a gameweek already complete sends one request and exits ("up to date"). Each run adds a line to `docs/fpl_fetch_log.jsonl`
(`"source": "elite_ownership"`).

Outputs: `data/ownership/elite_<season>_gw<NN>.parquet` (one row per player owned by anyone measured),
`data/ownership/elite_<season>_gw<NN>.json` (the same plus the validation), and
`data/forecasts/elite_ownership.json` (newest gameweek, copied to the website by `scripts/sync-data.mjs`).

## Measures (per player, as fractions)

| column | meaning |
|---|---|
| `own` | in the 15 |
| `start` | in the starting XI |
| `captain` | captain |
| `eo` | mean multiplier: XI 1, captain 2, triple captain 3, bench 0, bench under bench boost 1. The vice-captain counts as a starter (its armband only matters if the captain does not play, which is not known at the deadline) |

Each exists as `top10k_*` and `top100k_*`; the top-100k ones carry `top100k_*_moe`, the 95% sampling margin.
`overall_own` is FPL's own all-manager ownership for comparison.

Once a gameweek has been played, the picks endpoint returns the team after automatic substitutions (the
substitute swaps position with the starter it replaced). The script swaps them back, so XI, bench and captain
are as entered at the deadline. Captaincy is read from the `is_captain` flag, not the multiplier, for the same
reason.

## Design

* **Top 10k: census.** Standings pages 1-200 and every manager's picks (~10,000 requests). No sampling error.
* **Top 100k: census + stratified sample.** The top 10k is a tenth of the top 100k and is already known, so the
  sample is spent on ranks 10,001-100,000 only (pages 201-2000): 1,000 of the 1,800 pages at random, then 5 of the
  50 managers on each at random (5,000 managers). Every manager in the stratum has the same chance (1 in 18) of
  selection. Top-100k estimate = 0.1 x census + 0.9 x stratum estimate; margin = 1.96 x 0.9 x stratum SE. This
  is tighter than a plain random sample of 5,000 from the top 100k, about a tenth of which would land in the
  already-known top 10k.
* **Stratum SE**: two-stage sampling with equal cluster sizes (Cochran 1977, ch. 10):
  var = (1 - f1) s_b^2 / n + f1 (1 - f2) s_w^2 / (n m), with n pages of N, m managers of M = 50 per page,
  f1 = n/N, f2 = m/M, s_b^2 the variance of page means and s_w^2 the mean within-page variance.
  Taking few managers from many pages keeps the page (rank-neighbour) correlation small.
* The design is seeded by (project seed, gameweek), so a resumed run asks for the same managers.

## Validation

The same two-stage sampler run on the top 10k, where the census gives the truth: 100 of the 200 pages x 20
managers = 2,000 managers (more clustered than the production design, so a harder test), once for the reported
draw and 1,000 times for the coverage of the 95% margins. Errors are over players with >= 5% in the census.

First run, 2026-27 GW7 (fetched 2026-10-20 after the gameweek; 16,201 requests, 0 retries, 59.5 min;
10,000 top-10k managers with picks, 5,000 sampled from ranks 10,001-100,000; a triple-captain week: 35% of the
top 10k played it). Errors in percentage points (pp), players at >= 5% in the census (47 for ownership, 30 for
EO, 1 for captaincy):

| | ownership | EO | captaincy |
|---|---|---|---|
| one draw: mean abs error | 0.72 pp | 0.68 pp | 0.07 pp |
| one draw: max abs error | 2.7 pp | 2.8 pp (Palmer 65.2 vs 68.0) | 0.07 pp |
| one draw: share inside its 95% margin | 89% | 93% | 1/1 |
| 1,000 draws: mean abs error | 0.59 pp | 0.59 pp | 0.17 pp |
| 1,000 draws: coverage of the 95% margins | 94.4% | 94.8% | 93% |
| mean 95% margin (2,000 managers) | 1.4 pp | 1.5 pp | 0.4 pp |

The margins are honest (coverage ~95%) and the estimates unbiased to within the noise.
Production top-100k margins for GW7 (5,000 managers, x 0.9 for the census part): at most 1.3 pp for ownership
and EO (players near 50%), under 0.8 pp (median 0.1 pp) for players under 10%, 0.4 pp for captaincy. EO margins exceed 1 pp only for
players owned by 25-75%; a captain EO of e.g. 2.3 is known to ~1 pp.

## Timing limits

* **Picks are hidden until the deadline.** Before a deadline the newest numbers are *last* gameweek's teams:
  they miss this week's transfers, chips and captain changes. A captain EO in particular can move a lot over a
  week (fixture swings, injuries, a triple-captain week). Treat pre-deadline EO as a strong prior, not the
  current value. The deadline's true EO is available a minute after the deadline (the script can be run then
  with no other change).
* **Who counts as top 10k** is the standings at fetch time. Run right after a deadline, the standings are those
  after the previous gameweek, i.e. the managers who were elite when they picked. Run after the gameweek has
  been played (as the weekly refresh does), FPL may already have re-ranked, so the cohort is the elite *after*
  the gameweek, picked partly for having done well in it. The `standings_last_updated` field in the output
  records which ranking was read; `last_rank` in the cached standings gives the earlier rank.
* Reading 1,200 standings pages takes ~5 minutes; if FPL updates the ranking meanwhile, a manager can move
  between pages. Duplicates are dropped; the number of distinct ranking updates seen is recorded (5 during the
  GW7 run, with no duplicates in the top 10k: `last_updated_data` moves often without big reshuffles).
* A full first fetch for a gameweek is ~16,000 requests, about an hour. In the weekly refresh it runs after the
  forecast with a 100-minute cap (`--elite-minutes`); if cut short it writes nothing and the next run resumes.
  `--no-elite` skips it.
