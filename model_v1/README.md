# v1 — Dual pi-rating → Dixon-Coles Poisson model (Stage 1 + Stage 2)

Built from the Understat xG data in `understat/` (EPL, Bundesliga, La Liga,
Ligue 1, Serie A, RFPL — 2014 through the 2026 season, ~24,600 matches) and
directly implements Stage 1 and Stage 2 of the literature review
(`Literature Review` doc, "Literature-Grounded Evaluation of a Dual-Elo →
Poisson Correct-Score Model for Football Betting").

## Files

- `01_build_dataset.py` — joins each league's `*_matches.csv` (result) with
  `*_team_match_stats.csv` (non-penalty xG, "npxG") into one match-level
  table. Output: `matches_unified.csv`.
- `pi_rating_model.py` — the model itself: `PiRatingDixonColesModel` and the
  `walk_forward_nll` fitting objective.
- `fit_v1.py` — fits Stage 1/2 hyperparameters (home advantage, rating
  scale, xG/goals blend weight, attack/defence learning rates, league
  intercepts) by walk-forward Poisson likelihood. Output:
  `fitted_params_stage1.json`.
- `rho_and_sanity.py` — fits the Dixon-Coles rho parameter, then runs the
  sanity checks below. Output: `fitted_params_v1.json` (final hyperparameter
  set, this is the one to use), `walk_forward_predictions.csv` (every
  match's pre-update λ/μ, for later evaluation work).

Run order: `01_build_dataset.py` → `fit_v1.py` → `rho_and_sanity.py`.

## What v1 implements

**Stage 1 — core statistics**
1. Dixon-Coles tau correction on the four low-score cells (0-0, 0-1, 1-0,
   1-1), rho initialised at the literature default (-0.13) and then
   re-estimated by MLE on this data.
2. Pi-rating-style update mechanics (Constantinou & Fenton 2013) applied to
   the attack/defence structure the project actually uses (the SPI-style
   architecture, not a single overall Elo number): a discrepancy-based
   update (predicted vs. actual), a diminishing-returns transform
   ψ(e) = sign(e)·3·log₁₀(1+|e|) so blow-outs don't dominate a team's
   rating, and learning rates fit on data rather than hand-picked.
3. A log-linear ratings → Poisson-rate link (Maher 1982 / Dyte & Clarke
   2000): `log(λ_home) = c_league + home_adv + (attack_home - defence_away)/scale`,
   `log(λ_away) = c_league + (attack_away - defence_home)/scale`.

**Stage 2 — xG blend**
4. Ratings update on `alpha·npxG + (1-alpha)·goals`, with `alpha` fit as a
   hyperparameter rather than assumed. Understat is used as the single,
   fixed xG provider throughout, per the literature review's
   provider-consistency caveat. Non-penalty xG is used as the base, so
   penalties are implicitly handled by falling back to actual goals rather
   than being separately modelled — see caveats below.

**Not yet implemented (by design — later stages):**
- Stage 3 context features (home advantage crowd/league splits, squad
  availability, rest days/congestion, kickoff time).
- Stage 4 proper evaluation: this v1 fit is an **in-sample walk-forward
  sanity check**, not a rolling-origin cross-validated backtest, and there
  is no benchmark yet against a weighted-MLE Dixon-Coles model or
  vig-removed closing odds. Don't treat the fitted hyperparameters as final.
- Stage 5 gradient-boosted upgrade layered on top of the ratings.

## Fitted v1 hyperparameters

| parameter | value | notes |
|---|---|---|
| home_adv | 0.232 | log-scale; ≈ ×1.26 multiplier on home λ |
| scale | 2.28 | divisor mapping rating gap → log-rate |
| alpha (xG blend) | 0.472 | roughly an even blend of npxG and goals — less xG-weighted than the literature review expected; worth revisiting once Stage 4 CV is in place |
| lr_attack | 0.076 | |
| lr_defence | 0.067 | |
| rho (Dixon-Coles) | **-0.055** | literature default is -0.13; see caveat below |
| c_league | Bundesliga 0.244, EPL 0.197, Serie A 0.169, Ligue 1 0.149, La Liga 0.119, RFPL 0.097 | baseline log-goal rate per league |

Full precision values are in `fitted_params_v1.json`.

## Sanity checks (in-sample, walk-forward)

**Low-score frequencies — predicted vs empirical:**

| score | empirical | Dixon-Coles predicted | independent Poisson (no correction) |
|---|---|---|---|
| 0-0 | 7.07% | 8.95% | 8.32% |
| 1-1 | 11.91% | 12.09% | 11.46% |
| 1-0 | 9.60% | 10.35% | 10.98% |
| 0-1 | 7.53% | 8.41% | 9.04% |

The 1-0/0-1 direction matches the literature's prediction (independent
Poisson over-predicts these, the DC correction pulls them down toward
empirical). The 1-1 direction also matches (independent under-predicts
slightly, DC corrects upward). **The 0-0 cell doesn't match the textbook
story** — both independent and DC-corrected predictions *over*-predict 0-0
relative to empirical, and the DC correction (with the fitted, near-zero
rho) makes it slightly worse rather than better. Most likely explanation:
early-season "cold start" matches, where ratings haven't yet separated
teams, are pulling the average lambda/mu down and inflating predicted 0-0
frequency across the whole 2014-2026 sample. Worth re-checking with a
burn-in period excluded, which is natural to do alongside the Stage 4
rolling-origin backtest.

**Ratings sanity (final ratings after the full 2014-2026 walk-forward),
selected teams:**

- Manchester City: attack +1.30, defence +1.08
- Bayern Munich: attack +2.02, defence +0.81
- Barcelona: attack +1.74, defence +0.73
- Real Madrid: attack +1.22, defence +0.79
- Liverpool: attack +0.91, defence +0.37
- Manchester United: attack +0.90, defence +0.45
- Juventus: attack +0.92, defence +1.32
- Napoli: attack +0.61, defence +1.23
- Burnley: attack -0.41, defence -0.41

Rankings look right on inspection (elite attacking sides at the top,
Burnley — a well-known relegation-battler across this period — at the
bottom on both dimensions). This is not a substitute for a real
leaderboard/backtest but is a useful smoke test that the update mechanics
aren't producing garbage.

**Coarse 1X2 calibration** (in-sample, deciles of predicted home-win
probability vs actual home-win rate, ~2,460 matches/bucket): predicted and
actual track closely across the full range (e.g. predicted 0.167 vs actual
0.156 in the lowest decile, predicted 0.741 vs actual 0.773 in the
highest). Reasonable for a first pass, though this is in-sample and will be
optimistic — real calibration needs to be assessed out-of-sample in Stage 4.

## Caveats / open items for Stage 3-4

- **Penalties aren't modelled separately** as the literature review
  suggests — v1 uses npxG (which already excludes penalty xG) as the xG
  side of the blend but doesn't add a separate penalty-scoring term. Actual
  goals (which do include penalties) are still half the blend via `alpha`,
  so penalties aren't entirely invisible, just not explicitly modelled.
- **rho came out well below the literature default** (-0.055 vs -0.13) and
  the 0-0 cell doesn't fit the textbook under-prediction story — flagged
  above, needs investigation (burn-in exclusion, per-league rho, or
  checking whether the xG blend itself is muting the low-score dependence
  the correction is meant to capture).
- **alpha (xG weight) is lower than the literature review anticipated**
  (0.47 vs. an expected "heavy xG weight") — again, this is an in-sample
  fit; worth re-checking under proper CV.
- **Hyperparameter fit is in-sample walk-forward, not rolling-origin CV.**
  Everything in this doc should be read as "the pipeline runs and produces
  sensible output," not "these are the right hyperparameters." That's
  exactly what Stage 4 (RPS/log-loss, rolling-origin backtest, benchmark
  against weighted-MLE Dixon-Coles and vig-removed closing odds) is for.
- Leagues are fit with a shared home_adv/scale/alpha/learning-rates and only
  league-specific intercepts — matches the literature review's "pool
  leagues with league-specific intercepts" recommendation, but hasn't been
  tested against fully separate per-league fits.
