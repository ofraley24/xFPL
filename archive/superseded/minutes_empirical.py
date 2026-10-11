#!/usr/bin/env python3
"""
Empirical minutes distributions measured from 9 seasons of real Premier
League team sheets (2016-17 .. 2024-25, 130,313 named-squad rows).

DROP-IN REPLACEMENT for EMPIRICAL_START_MINUTES / EMPIRICAL_SUB_MINUTES in
player_layer.py. The critical difference is structural, not numerical:

    shipped:  p_start * D_start  +  (1 - p_start) * D_sub
    here:     p_start * D_start  +  (1 - p_start) * [ p_appear * D_sub
                                                      + (1 - p_appear) * delta(0) ]

The shipped form has no atom at zero minutes -- a benched player is assumed
to come on. He does not: across the sample he stays on the bench 60.2% of
the time, so the shipped prior credits him with 17.8 expected minutes when
the truth is 7.8. Because the scorer denominator is a SUM over the squad,
that 2.29x per-player overstatement propagates straight into every
normalisation. This is the denominator leak, measured rather than bounded.

TWO CONDITIONERS, both known before kickoff, both large:

  position  P(appears | benched) runs 0.006 (GK) to 0.696 (AM). The single
            biggest factor by far.
  era       The sub rules moved underneath this data. 3 subs / 7-man bench
            (2016-19), 3 subs / 9-man bench (2020-22, the LOWEST appearance
            rate in the sample), 5 subs / 9-man bench (2022- ). Ignoring
            this misstates P(appears|benched) by up to 50% relative.

Expected game state (favourite/underdog) was tested and is second-order --
see test_odds_conditioning.py. It is not carried here.
"""
import numpy as np

# minute bucket midpoints for the histograms below (5-minute bins, 0..90)
BINS = [2.5, 7.5, 12.5, 17.5, 22.5, 27.5, 32.5, 37.5, 42.5, 47.5,
        52.5, 57.5, 62.5, 67.5, 72.5, 77.5, 82.5, 87.5]

ERAS = ("3sub", "3sub_big_bench", "5sub")

# ----------------------------------------------------------------------
# P(appears | benched), by era and position. THE ATOM UNDERSTAT CANNOT SEE.
# ----------------------------------------------------------------------
P_APPEAR_BENCHED = {
    "3sub":           {"GK": 0.013, "DF": 0.255, "MF": 0.499, "AM": 0.574, "FW": 0.636},
    "3sub_big_bench": {"GK": 0.006, "DF": 0.200, "MF": 0.382, "AM": 0.476, "FW": 0.523},
    "5sub":           {"GK": 0.016, "DF": 0.363, "MF": 0.558, "AM": 0.696, "FW": 0.676},
}

# ----------------------------------------------------------------------
# E[minutes | started], by era and position.
# ----------------------------------------------------------------------
E_MIN_STARTED = {
    "3sub":           {"GK": 89.6, "DF": 87.4, "MF": 84.0, "AM": 80.8, "FW": 81.4},
    "3sub_big_bench": {"GK": 89.8, "DF": 86.7, "MF": 83.7, "AM": 80.6, "FW": 81.5},
    "5sub":           {"GK": 89.4, "DF": 85.2, "MF": 80.9, "AM": 81.3, "FW": 78.5},
}

# ----------------------------------------------------------------------
# E[minutes | benched AND appeared]. Strikingly INVARIANT to era: the sub
# rules change WHETHER you come on, not how long you get once you do.
# ----------------------------------------------------------------------
E_MIN_SUB_APPEARED = {
    "3sub":           {"GK": 36.7, "DF": 20.3, "MF": 19.2, "AM": 21.6, "FW": 19.4},
    "3sub_big_bench": {"GK": 33.7, "DF": 22.1, "MF": 19.9, "AM": 22.2, "FW": 19.1},
    "5sub":           {"GK": 37.9, "DF": 18.9, "MF": 19.1, "AM": 22.6, "FW": 19.0},
}


def era_for(season: int, date=None, subs_allowed: int | None = None,
            bench_size: int | None = None) -> str:
    """Which sub-rule regime a match falls in.

    Prefer passing the observed subs_allowed/bench_size. Falling back on the
    season alone is fine except for 2019-20, which changed mid-season at the
    COVID restart (2020-06-17), so pass `date` for that season.
    """
    if subs_allowed is not None and bench_size is not None:
        if subs_allowed >= 5:
            return "5sub"
        return "3sub_big_bench" if bench_size >= 8 else "3sub"
    if season >= 2022:
        return "5sub"
    if season in (2020, 2021):
        return "3sub_big_bench"
    if season == 2019 and date is not None:
        import datetime as _dt
        cutoff = _dt.date(2020, 6, 17)
        d = date.date() if hasattr(date, "date") else date
        return "5sub" if d >= cutoff else "3sub"
    return "3sub"


def expected_minutes(is_starter: bool, position: str, era: str = "5sub") -> float:
    """Unconditional expected minutes -- the quantity the denominator needs.

    For a benched player this is p_appear * E[min | appeared], NOT
    E[min | appeared]. Using the latter is the leak.
    """
    pos = position if position in ("GK", "DF", "MF", "AM", "FW") else "MF"
    if is_starter:
        return E_MIN_STARTED[era][pos]
    return P_APPEAR_BENCHED[era][pos] * E_MIN_SUB_APPEARED[era][pos]


def minutes_distribution(is_starter: bool, position: str, era: str = "5sub",
                         hist_source: dict | None = None):
    """(minutes, probs) arrays for MinutesDistribution, including the zero atom.

    `hist_source` is the parsed minutes_distributions.json; when supplied the
    shape comes from the measured histogram rather than the summary moments.
    """
    pos = position if position in ("GK", "DF", "MF", "AM", "FW") else "MF"
    key = f"{era}|{pos}"
    if is_starter:
        if hist_source and key in hist_source.get("start", {}):
            return np.array(BINS), np.array(hist_source["start"][key]["hist"])
        # degenerate fallback: all mass at the mean
        return np.array([E_MIN_STARTED[era][pos]]), np.array([1.0])

    p = P_APPEAR_BENCHED[era][pos]
    if hist_source and key in hist_source.get("bench_minutes", {}):
        mins = np.array([0.0] + BINS)
        cond = np.array(hist_source["bench_minutes"][key]["hist"])
        probs = np.concatenate([[1 - p], p * cond / max(cond.sum(), 1e-12)])
        return mins, probs
    return (np.array([0.0, E_MIN_SUB_APPEARED[era][pos]]),
            np.array([1 - p, p]))


if __name__ == "__main__":
    print("expected minutes, 5-sub era (the regime in force now)")
    print(f"{'pos':<5}{'started':>10}{'benched':>10}{'benched-if-always-on':>24}")
    for pos in ("GK", "DF", "MF", "AM", "FW"):
        b = expected_minutes(False, pos, "5sub")
        naive = E_MIN_SUB_APPEARED["5sub"][pos]
        print(f"{pos:<5}{expected_minutes(True, pos, '5sub'):>10.1f}"
              f"{b:>10.1f}{naive:>24.1f}")
    print("\nthe last column is what the shipped prior effectively assumes.")
