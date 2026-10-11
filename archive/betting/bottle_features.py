"""Favourite-perspective features on top of context.pkl. Imported by the analysis scripts."""
import numpy as np, pandas as pd

PRIME = {"E0": 16.0, "SP1": 20.5, "D1": 17.5, "I1": 20.5, "F1": 20.5}  # Sunday prime-time slot, local start >=


def load(market="close"):
    c = pd.read_pickle("context.pkl")
    pre = {"close": "pc", "open": "po", "b365": "pb"}[market]
    c = c[c[f"{pre}H"].notna()].copy()
    c["mH"], c["mD"], c["mA"] = c[f"{pre}H"], c[f"{pre}D"], c[f"{pre}A"]
    fav_home = c.mH >= c.mA
    c["fav_home"] = fav_home.astype(int)
    c["p_fav"] = np.where(fav_home, c.mH, c.mA)
    c["p_dog"] = np.where(fav_home, c.mA, c.mH)
    c["p_draw"] = c.mD
    gh, ga = c.FTHG.values, c.FTAG.values
    c["draw"] = (gh == ga).astype(float)
    c["fav_win"] = np.where(fav_home, gh > ga, ga > gh).astype(float)
    c["dog_win"] = 1 - c.draw - c.fav_win
    # closing decimal odds for the draw and the favourite (for ROI)
    if market == "close":
        c["odds_D"] = pd.to_numeric(c.PSCD, errors="coerce")
        c["odds_fav"] = np.where(fav_home, pd.to_numeric(c.PSCH, errors="coerce"), pd.to_numeric(c.PSCA, errors="coerce"))
        c["odds_dog"] = np.where(fav_home, pd.to_numeric(c.PSCA, errors="coerce"), pd.to_numeric(c.PSCH, errors="coerce"))

    def side(name):
        return np.where(fav_home, c[f"h_{name}"], c[f"a_{name}"]), np.where(fav_home, c[f"a_{name}"], c[f"h_{name}"])

    for n in ["P", "rem", "pos", "pts", "gap_lead", "gap_top4", "gap_rel", "title_race", "top4_race", "rel_fight",
              "dead", "rest", "last_fav_drop", "form_vs_mkt", "rivals_won_since", "rivals_dropped_since", "is_leader", "ppg"]:
        c[f"fav_{n}"], c[f"dog_{n}"] = side(n)
    lf, ld = side("last_res")
    c["fav_last_lost"] = (lf == "L").astype(int)
    c["fav_last_drew"] = (lf == "D").astype(int)
    c["midseason"] = (c.fav_P >= 10).astype(int)
    c["late"] = ((c.fav_rem <= 8) & (c.fav_P >= 10)).astype(int)
    c["sunday"] = (c.loc_dow == 6).astype(int)
    c["prime_time"] = ((c.loc_dow == 6) & (c.loc_hour >= c.Div.map(PRIME))).astype(int)
    c["super_sunday"] = ((c.Div == "E0") & (c.loc_dow == 6) & (c.loc_hour >= 16.0)).astype(int)
    c["solo"] = (c.concurrent == 0).astype(float).where(c.concurrent.notna())
    c["fri_mon"] = c.loc_dow.isin([0, 4]).astype(int)
    c["early_ko"] = (c.loc_hour < 13.5).astype(int)
    c["big_vs_big"] = ((c.fav_pos <= 6) & (c.dog_pos <= 6) & (c.fav_P >= 10)).astype(int)
    c["fav_in_race"] = ((c.fav_title_race == 1) | (c.fav_top4_race == 1)).astype(int)
    c["fav_title_race_late"] = (c.fav_title_race * c.late).astype(int)
    c["fav_race_rival_won"] = ((c.fav_in_race == 1) & (c.fav_rivals_won_since > 0)).astype(int)
    c["fav_race_rival_dropped"] = ((c.fav_in_race == 1) & (c.fav_rivals_dropped_since > 0)).astype(int)
    c["fav_title_rival_won"] = ((c.fav_title_race == 1) & (c.fav_rivals_won_since > 0)).astype(int)
    c["fav_title_rival_dropped"] = ((c.fav_title_race == 1) & (c.fav_rivals_dropped_since > 0)).astype(int)
    c["fav_plays_last"] = c.plays_last_in_round
    c["fav_last_in_race"] = ((c.fav_in_race == 1) & (c.plays_last_in_round == 1)).astype(int)
    c["prime_x_race"] = ((c.prime_time == 1) & (c.fav_in_race == 1)).astype(int)
    c["dog_rel_late"] = ((c.dog_rel_fight == 1) & (c.late == 1)).astype(int)
    c["dog_dead_late"] = c.dog_dead
    c["fav_dead_late"] = c.fav_dead
    c["both_dead"] = ((c.fav_dead == 1) & (c.dog_dead == 1)).astype(int)
    c["fav_leader"] = c.fav_is_leader
    c["fav_crisis"] = (c.fav_form_vs_mkt <= -4).astype(float).where(c.fav_form_vs_mkt.notna())
    c["strong_fav"] = (c.p_fav >= 0.6).astype(int)
    c["top_club_fav"] = ((c.fav_pos <= 4) & (c.fav_P >= 10) & (c.p_fav >= 0.5)).astype(int)
    return c
