# Draft entry for `PROTOCOL_AMENDMENTS.md` (not yet adopted; the date is the day it would be adopted)

**2026-12-10: the spline calibration of the goal and assist index uses a full-rank basis.**
The calibration design was an intercept plus patsy's natural cubic spline basis `cr()` (knots at the 50/90/98%
quantiles of the pool's log index). The `cr()` columns sum to 1, so the 6-column design had rank 5: the Poisson
GLM's coefficients and covariance were not identified, and the simulation draws the calibration from that
covariance. On the Mac every saved fit happened to be benign (|params| <= 6.7, covariance diagonal <= 4.2), but on
the Windows laptop the same pools gave degenerate fits for 3 of 14 refits (dev 2024-25: |params| about 7e11,
simulated mean xP 55 instead of 3.3); gate G6 would have blocked such a forecast. The design now drops the intercept
(the `cr()` basis spans the constant): the same function space, rank 5 of 5. Measured on every saved model's pool,
the point calibration factor is unchanged to a relative 6e-9 and the new covariance equals the old one mapped onto
the new basis to 7e-5 (`analysis/35_spline_calibration_check.py`, `docs/SPLINE_CALIBRATION_RANK.md`). Models saved
before the change keep their 6-column basis (their calibration has no `basis` key), so the live 2026-27 model's
forecasts are bit-identical; models fitted from now on use the new basis, which changes forecasts only by
simulation noise (one fewer normal per calibration draw shifts the random stream; dev 2024-25 mean xP 3.335 vs the
Mac's 3.336). No model, coefficient or forecast was changed.
