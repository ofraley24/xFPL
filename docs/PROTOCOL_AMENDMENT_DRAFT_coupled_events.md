**DRAFT, not applied. 2026-12-XX (date of adoption): coupled match events in the simulator (`13_xp_model.simulate_fold`, switch `COUPLED_EVENTS`).**
Until now each player's goals, assists and goals conceded were drawn independently, so within a match nothing linked
a clean sheet to the opposing team's goals, or a goal to a teammate's assist. Measured on the development folds
2019-20 to 2024-25 (1,000 draws per row, same fitted models and minutes probabilities as the saved dev run), the
residual correlation between a player's goals and a teammate's assists is +0.062 (95% CI 0.058 to 0.066) against
0.002 implied by the independent draws; teammates' goals and teammates' assists are uncorrelated (-0.001, matching
the model); and in about 20% of simulated matches a team kept a clean sheet while the opposing players scored.
The simulator now draws a team's goals as the sum of its simulated starters' goals (open play, penalties) plus the
opponent's own goals plus a Poisson remainder for goals by players outside the rows (mainly substitutes), whose rate is
set so that expected team goals equal the conceded-goals model's rate; the opposing players' conceded counts are drawn
from that total (thinned in the roughly 17% of draws where the starters' expected goals already exceed the conceded
rate, so the clean-sheet marginal is kept); and each open-play goal is assisted with a probability set so that expected
assists are unchanged, the assister drawn from the scorer's teammates, never the scorer, with weights balanced so each
player's expected assists equal the fitted value. The extra draws use their own random stream
(`default_rng(SEED + 31 * start year)`); every other component keeps exactly its earlier random numbers.
What does not change: the fitted models, coefficients, calibration, features, gates and every archived forecast (none
is regenerated). Individual marginals are preserved: over all dev folds, mean goals 0.1100 -> 0.1100, clean sheets
0.2800 -> 0.2803, conceded points -0.2126 -> -0.2127, assists 0.0988 -> 0.0978 (-1.0%), bonus unchanged in total, mean
xP 3.3824 -> 3.3801. By position, mean xP moves DEF +0.014, GKP +0.021, MID -0.024, FWD +0.004 (the bonus ranking
responds to the new joint structure; not separately verified). Individual log score of the points distribution: +0.003
(95% CI -0.001 to +0.007), i.e. unchanged. Joint groups (full points including bonus and cards; groups chosen from the
simulated mean, not the outcome), paired log score coupled minus independent, bootstrap over fixtures: a team's total
+0.058 (0.043 to 0.077, 6/6 folds better); top three players of a team +0.018 (0.006 to 0.030, 5/6); top attacker plus
the opposing defence and goalkeeper +0.036 (0.023 to 0.047, 6/6). The simulated spread of a team's total matches the
realised spread better (ratio of simulated to realised sd 0.86 -> 0.97; team totals outside the simulated 5-95% range
19% -> 12%).
Limits, stated: (1) the two fixes that restored the marginals were chosen from dev-fold marginals, not from scores, but
the whole design was assessed on the same folds and has not been run on the sealed 2025-26 season; (2) in the thinned
draws the conceded count can be below the opposing team's simulated goals, a deliberate trade for a calibrated clean
sheet; a cleaner fix (soft conservation of player goal rates against the team total, elasticity about 0.25) would touch
the goal calibration and is not part of this change; (3) assists run 1% below the fitted marginal, cause not found;
(4) lineups are not sampled jointly (minutes remain independent given a start), so rotation and substitution
correlation is not modelled; (5) gate G6 (closed-form clean sheet against the simulated one) was checked on the dev
output only: mean difference -0.0002, maximum 0.060 (limit 0.005 and 0.08); (6) simulation takes about 25% longer.
Adoption checks before use: run `26_forecast.py` to the end with `COUPLED_EVENTS = True` on the next gameweek and
confirm G1-G8 pass; forecasts from the adoption date use the new simulation and the track record must note the date.
Rollback: `COUPLED_EVENTS = False` reproduces the earlier output exactly (verified: maximum difference 0.0 against the
saved dev predictions on two folds).
