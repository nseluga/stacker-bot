"""Tests for scripts/plot_value_profiles.py (stage plan `specialist_analysis`, stage 3)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from plot_value_profiles import (
    ALL_CHOICES,
    CHOICE_DECILES,
    EXPLAINED_SHARE,
    GAP,
    MIN_CELL_DEALS,
    PASSED_SHOULD_PLAY,
    PLAYED_SHOULD_PASS,
    RUNNER_UP,
    SITUATION,
    SITUATION_CELL,
    calibration_table,
    choice_gap_rows,
    error_cell_table,
    opening_strength_table,
    rank_value_table,
)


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


# catches: the gap taken from the wrong end (chosen − move) or against the wrong move (by index, or
# against the lowest Q): the net chose move 1 (top Q), move 0 scored 2 more in its playout.
def test_rank_two_gap_is_move_minus_chosen():
    row = {"deal": 0, "legal_moves": 2, "net_rank": [2, 1], "chosen_index": 1, "playout_values": [2, 0]}
    table = rank_value_table({"self": [row]}, np.random.default_rng(0))
    gaps = []
    for table_row in table:
        if table_row["view"] == ALL_CHOICES and table_row["measure"] == GAP:
            gaps.append((table_row["rank"], table_row["value"]))
    assert gaps == [("2", 2.0)]


def playout_row(deal, leading, q_values, chosen_index, playout_values, move_patterns):
    """A playout-table row early in the hand, holding the fields A3 reads."""
    row = {"deal": deal, "rotation": 0, "seat": 0, "leading": leading, "own_cards_left": 13, "turn_index": 0,
           "q_values": q_values, "chosen_index": chosen_index, "playout_values": playout_values,
           "move_patterns": move_patterns}
    for seat in range(4):
        row[f"cards_left_{seat}"] = 13
    return row


def gaps_by_measure(row):
    """{measure: gap} of one choice."""
    gaps = {}
    for gap_row in choice_gap_rows(row):
        gaps[gap_row["measure"]] = gap_row["gap"]
    return gaps


# catches: the runner-up taken by index (move 1, gap 0) or by lowest Q, or the gap sign flipped (−2).
def test_runner_up_is_the_next_highest_q():
    row = playout_row(0, True, [0.9, 0.1, 0.5], 0, [0, 0, 2], ["single", "single", "pair"])
    assert gaps_by_measure(row) == {RUNNER_UP: 2}


# catches: the pass swap built against the wrong move, or put under the other measure: the net passed
# and its top-Q play (move 2, not the higher-scoring but lower-Q move 1) scored 2 more.
def test_passed_should_play_uses_top_q_play():
    row = playout_row(0, False, [0.9, 0.1, 0.5], 0, [0, 3, 2], ["pass", "single", "pair"])
    gaps = gaps_by_measure(row)
    assert PLAYED_SHOULD_PASS not in gaps
    assert gaps[PASSED_SHOULD_PLAY] == 2


# catches: agreement built with "or" or "and" swapped: only the self field's cell clears 0.
def test_agreement_names_the_one_flagging_field():
    self_rows = []
    heuristic_rows = []
    for deal in range(MIN_CELL_DEALS):
        self_rows.append(playout_row(deal, True, [0.9, 0.5], 0, [0, 2], ["single", "pair"]))
        heuristic_rows.append(playout_row(deal, True, [0.9, 0.5], 0, [0, 0], ["single", "pair"]))
    table = error_cell_table({"self": self_rows, "heuristic": heuristic_rows}, np.random.default_rng(0))
    labels = []
    for table_row in table:
        if table_row["measure"] == RUNNER_UP and table_row["view"] == SITUATION_CELL:
            labels.append(table_row["agreement"])
    assert labels == ["self only", "self only"]


# catches: the deal minimum not applied: one deal gives a zero-width CI that clears 0 by itself.
def test_single_deal_cell_is_not_flagged():
    row = playout_row(0, True, [0.9, 0.5], 0, [0, 2], ["single", "pair"])
    for table_row in error_cell_table({"self": [row]}, np.random.default_rng(0)):
        assert table_row["low"] > 0
        assert table_row["flagged"] is False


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
