"""
Prototype extension of v1: calendar-time uncertainty scaling for the
season-transition problem (summer transfer window / coaching changes
causing high early-season variance).

This implements the "principled version of a bigger early-season K" option
discussed with the user, combining two well-documented ideas rather than a
hand-picked grace period + step-down schedule:

  - Glicko (Glickman): a team's rating uncertainty grows with elapsed time
    since its last observed match:  RD_new^2 = RD_old^2 + c^2 * days_elapsed.
  - A simple Bayesian/Kalman-style precision update (the same spirit as
    Rue & Salvesen 2000 and Koopman & Lit 2015's dynamic-rating state-space
    models cited in the literature review, simplified to 1D): each match
    played reduces uncertainty by adding a fixed amount of "information" in
    precision (1/variance) space:  1/sigma2_new = 1/sigma2_grown + m_info.

Each team carries a single scalar uncertainty sigma2 (applied equally to
its attack and defence learning rate). Before each of its matches, sigma2
is grown by the number of days since that team's previous match in this
dataset -- so a normal ~7-day gap between league matches barely moves it,
while a ~60-90 day close season inflates it substantially. The team's
learning-rate multiplier for that match is `sigma2_grown / sigma2_ref`
(sigma2_ref = 1/m_info, the asymptotic variance with zero elapsed-day
growth), so the multiplier is exactly 1.0 in a hypothetical zero-gap
steady state and >1 after any real gap. After the match, sigma2 shrinks
back down via the precision update above.

This is deliberately NOT season-aware (no explicit "is this a new season"
flag) -- it only reacts to the actual calendar gap between a team's
matches, which handles mid-season postponements/international breaks the
same principled way it handles the summer close season, and avoids the
discontinuity a hard "N-game grace period" would introduce.

Separately, this file leaves a hook (`preseason_priors`) for blending a
team's rating toward an external prior (e.g. a Transfermarkt-value-informed
estimate, as the user's previous model does) at the first match a team is
seen -- not fitted here since no squad-value data is connected to this
project yet, but the interface is ready for it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.stats import poisson

from pi_rating_model import psi, RatingState


@dataclass
class UncertaintyState(RatingState):
    sigma2: dict = field(default_factory=dict)
    last_date: dict = field(default_factory=dict)

    def ensure(self, team: str, sigma2_init: float):
        self.attack.setdefault(team, 0.0)
        self.defence.setdefault(team, 0.0)
        self.sigma2.setdefault(team, sigma2_init)


class UncertaintyPiRatingDixonColesModel:
    """v1 pi-rating model + Glicko/Kalman-style calendar-time uncertainty scaling."""

    def __init__(
        self,
        home_adv: float,
        scale: float,
        alpha: float,
        lr_attack: float,
        lr_defence: float,
        league_intercepts: dict,
        q_day: float,       # process-noise variance added per elapsed day (Glicko's c^2)
        m_info: float,      # precision (1/variance) gained per match observed
        sigma2_init: float, # starting uncertainty for a team's first-ever match
        mult_cap: float = 4.0,  # cap on the learning-rate multiplier (stability)
        rho: float = -0.13,
        psi_const: float = 3.0,
        preseason_priors: dict | None = None,  # {team: (attack_prior, defence_prior)}, optional
        preseason_prior_weight: float = 0.0,   # 0 = disabled (default); hook for future use
    ):
        self.home_adv = home_adv
        self.scale = scale
        self.alpha = alpha
        self.lr_attack = lr_attack
        self.lr_defence = lr_defence
        self.league_intercepts = league_intercepts
        self.q_day = q_day
        self.m_info = m_info
        self.sigma2_init = sigma2_init
        self.sigma2_ref = 1.0 / m_info  # asymptotic variance at zero elapsed-day growth
        self.mult_cap = mult_cap
        self.rho = rho
        self.psi_const = psi_const
        self.preseason_priors = preseason_priors or {}
        self.preseason_prior_weight = preseason_prior_weight
        self.ratings: dict[str, UncertaintyState] = {}

    def _state(self, league: str) -> UncertaintyState:
        if league not in self.ratings:
            self.ratings[league] = UncertaintyState()
        return self.ratings[league]

    def _grow_and_mult(self, st: UncertaintyState, team: str, date) -> float:
        st.ensure(team, self.sigma2_init)
        last = st.last_date.get(team)
        if last is None:
            days = 0.0
            # first sighting: apply preseason prior blend if configured (hook, unused by default)
            if team in self.preseason_priors and self.preseason_prior_weight > 0:
                pa, pd_ = self.preseason_priors[team]
                w = self.preseason_prior_weight
                st.attack[team] = (1 - w) * st.attack[team] + w * pa
                st.defence[team] = (1 - w) * st.defence[team] + w * pd_
        else:
            days = max((date - last).total_seconds() / 86400.0, 0.0)
        st.last_date[team] = date

        grown = st.sigma2[team] + self.q_day * days
        mult = min(grown / self.sigma2_ref, self.mult_cap)
        return grown, mult

    def predict_lambdas(self, league: str, home: str, away: str, date):
        st = self._state(league)
        grown_h, mult_h = self._grow_and_mult(st, home, date)
        grown_a, mult_a = self._grow_and_mult(st, away, date)
        att_h, def_h = st.attack[home], st.defence[home]
        att_a, def_a = st.attack[away], st.defence[away]
        c = self.league_intercepts[league]
        log_lh = c + self.home_adv + (att_h - def_a) / self.scale
        log_la = c + (att_a - def_h) / self.scale
        return math.exp(log_lh), math.exp(log_la), grown_h, grown_a, mult_h, mult_a

    def update(self, league: str, home: str, away: str, gh: int, ga: int,
               npxg_h: float, npxg_a: float, date):
        st = self._state(league)
        lam_h, lam_a, grown_h, grown_a, mult_h, mult_a = self.predict_lambdas(league, home, away, date)

        blend_h = self.alpha * npxg_h + (1 - self.alpha) * gh
        blend_a = self.alpha * npxg_a + (1 - self.alpha) * ga

        err_h = blend_h - lam_h
        err_a = blend_a - lam_a

        # learning-rate multipliers: home team's attack move + away team's defence move
        # both stem from the home side's match involvement, so both use mult_h (and
        # symmetrically mult_a for the away side's attack / home side's defence move).
        d_att_h = self.lr_attack * mult_h * psi(err_h, self.psi_const)
        d_def_a = -self.lr_defence * mult_a * psi(err_h, self.psi_const)
        d_att_a = self.lr_attack * mult_a * psi(err_a, self.psi_const)
        d_def_h = -self.lr_defence * mult_h * psi(err_a, self.psi_const)

        st.attack[home] += d_att_h
        st.defence[away] += d_def_a
        st.attack[away] += d_att_a
        st.defence[home] += d_def_h

        # Bayesian precision update: the match just observed reduces uncertainty
        st.sigma2[home] = 1.0 / (1.0 / grown_h + self.m_info)
        st.sigma2[away] = 1.0 / (1.0 / grown_a + self.m_info)

        return lam_h, lam_a, mult_h, mult_a

    # -- Dixon-Coles score matrix (identical to v1) --------------------------
    def tau(self, x: int, y: int, lam: float, mu: float) -> float:
        if x == 0 and y == 0:
            return 1 - lam * mu * self.rho
        if x == 0 and y == 1:
            return 1 + lam * self.rho
        if x == 1 and y == 0:
            return 1 + mu * self.rho
        if x == 1 and y == 1:
            return 1 - self.rho
        return 1.0

    def score_matrix(self, lam: float, mu: float, max_goals: int = 10) -> np.ndarray:
        xs = np.arange(max_goals + 1)
        px = poisson.pmf(xs, lam)
        py = poisson.pmf(xs, mu)
        mat = np.outer(px, py)
        for x in (0, 1):
            for y in (0, 1):
                mat[x, y] *= self.tau(x, y, lam, mu)
        return mat / mat.sum()


def walk_forward_nll_uncertainty(df: pd.DataFrame, params: dict, leagues: list[str],
                                  return_details: bool = False):
    """Same objective as v1's walk_forward_nll, plus the uncertainty hyperparameters."""
    model = UncertaintyPiRatingDixonColesModel(
        home_adv=params["home_adv"],
        scale=params["scale"],
        alpha=params["alpha"],
        lr_attack=params["lr_attack"],
        lr_defence=params["lr_defence"],
        league_intercepts={lg: params[f"c_{lg}"] for lg in leagues},
        q_day=params["q_day"],
        m_info=params["m_info"],
        sigma2_init=params["sigma2_init"],
        mult_cap=params.get("mult_cap", 4.0),
        rho=params.get("rho", -0.13),
    )
    nll = 0.0
    details = []
    for row in df.itertuples(index=False):
        lam_h, lam_a, mult_h, mult_a = model.update(
            row.league, row.home_team, row.away_team,
            row.home_goals, row.away_goals, row.home_npxG, row.away_npxG,
            row.date,
        )
        step_nll = -poisson.logpmf(row.home_goals, lam_h) - poisson.logpmf(row.away_goals, lam_a)
        nll += step_nll
        if return_details:
            details.append((row.league, row.date, row.home_team, row.away_team,
                             lam_h, lam_a, mult_h, mult_a, step_nll))
    if return_details:
        cols = ["league", "date", "home_team", "away_team", "lam", "mu", "mult_h", "mult_a", "nll"]
        return nll, model, pd.DataFrame(details, columns=cols)
    return nll, model
