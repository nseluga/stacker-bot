"""Tests for scripts/plot_value_profiles.py (stage plan `specialist_analysis`, stage 3)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from plot_value_profiles import CHOICE_DECILES, EXPLAINED_SHARE, SITUATION, calibration_table, opening_strength_table


def value_row(deal, forced, q, points):
    """A decision row holding only the fields calibration_table reads: a lead on 13 cards."""
    if forced:
        legal_moves = 1
    else:
        legal_moves = 2
    return {"deal": deal, "forced": forced, "chosen_q": q, "final_points": points,
            "leading": True, "own_cards_left": 13, "legal_moves": legal_moves}


def mean_of(table, view, measure):
    """Every bin's value for one view and measure of the single group "g"."""
    values = []
    for row in table:
        if (row["group"], row["view"], row["measure"]) == ("g", view, measure):
            values.append(row["value"])
    return values


# catches: bias computed as Q − points (the sign that would call an overconfident net underconfident).
def test_bias_is_points_minus_q():
    rows = [value_row(0, False, 1.0, 0), value_row(1, False, 1.0, 0), value_row(0, True, 0.5, 0)]
    table = calibration_table({"g": rows}, np.random.default_rng(0))
    assert mean_of(table, SITUATION, "bias") == [-1.0]


# catches: forced turns pooled into the choice bins (their points would pull the choice means).
def test_forced_rows_stay_out_of_choice_bins():
    rows = [value_row(0, False, 1.0, 0), value_row(1, False, 1.0, 0), value_row(0, True, 0.0, 2)]
    table = calibration_table({"g": rows}, np.random.default_rng(0))
    for points in mean_of(table, CHOICE_DECILES, "points"):
        assert points == 0


def opening_values(table, measure):
    """Every decile's value for one measure of an opening_strength_table result."""
    values = []
    for row in table:
        if row["measure"] == measure:
            values.append(row["value"])
    return values


# catches: the opening taken from a later decision (rows listed out of turn order); a win counted as
# any points (second out would count); the explained share not 1 when points follow the deciles exactly.
def test_opening_strength_known_answer():
    rows = []
    for deal in range(10):
        if deal < 5:
            points = 1
        else:
            points = 2
        # The later decision is listed first and carries the reversed Q.
        rows.append({"deal": deal, "seat": 0, "turn_index": 4, "chosen_q": 9.0 - deal, "final_points": points})
        rows.append({"deal": deal, "seat": 0, "turn_index": 0, "chosen_q": float(deal), "final_points": points})
    table = opening_strength_table(rows, np.random.default_rng(0))
    assert opening_values(table, "Q") == [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    assert opening_values(table, "win share") == [0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    assert opening_values(table, EXPLAINED_SHARE) == [1.0]
