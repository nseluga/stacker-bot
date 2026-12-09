"""Tests for scripts/error_tests/rare_cells.py (stage plan `specialist_analysis`, stage 4 piece 2, R1)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from error_tests.error_cells import MIN_DECISIONS, RUNNER_UP
from error_tests.rare_cells import BIAS, SQUARED_ERROR, calibration_verdict, rare_cell_calibration_table, rare_cell_gap_table, rare_cell_verdicts


def lead_row(field, deal, chosen_pattern, runner_up_gap):
    """A lead on seat 0, everyone on 10 cards: the net picks chosen_pattern (rank 1) over a rank-2 move
    that plays out runner_up_gap points better. Leads have no pass, so only a RUNNER_UP gap."""
    return {"field": field, "deal": deal, "seat": 0, "turn_index": 0, "leading": True, "own_cards_left": 10,
            "cards_left_0": 10, "cards_left_1": 10, "cards_left_2": 10, "cards_left_3": 10,
            "move_patterns": [chosen_pattern, "other"], "net_rank": [1, 2], "chosen_index": 0,
            "playout_values": [0, runner_up_gap]}


def by_field(table):
    """The RUNNER_UP rows of a table, keyed by field."""
    rows = {}
    for row in table:
        if row["gap"] == RUNNER_UP:
            rows[row["field"]] = row
    return rows


# catches: rarity counted per field, and rarity counted over all fields pooled. The pair-lead cell
# is common in self-play (MIN_DECISIONS) but met only 3 times vs heuristics: counted per field it
# would turn rare. The single-lead cell is met once in self-play but MIN_DECISIONS times vs
# heuristics: pooled, it would turn common and the heuristic row would have no rare side.
def test_rarity_comes_from_self_field():
    rows = []
    for deal in range(MIN_DECISIONS):
        rows.append(lead_row("self", deal, "pair", 0))
    rows.append(lead_row("self", 0, "single", 0))
    for deal in range(3):
        rows.append(lead_row("heuristic", deal, "pair", 0))
    for deal in range(MIN_DECISIONS):
        rows.append(lead_row("heuristic", deal, "single", 0))

    heuristic = by_field(rare_cell_gap_table(rows, np.random.default_rng(0)))["heuristic"]
    assert heuristic["n_common"] == 3
    assert heuristic["n_rare"] == MIN_DECISIONS


# catches: the difference's sign flipped (common − rare), and rare rows averaged per deal first.
# Rare (single-lead) gaps: deal 0 has three +1, deal 1 one −1. Pooled over rows: 2 / 4 = +0.5;
# per-deal means would give (1 − 1) / 2 = 0. Common gaps are all 0, so rare − common = +0.5.
def test_rare_minus_common_known_answer():
    rows = []
    for deal in range(MIN_DECISIONS):
        rows.append(lead_row("self", deal, "pair", 0))
    for _repeat in range(3):
        rows.append(lead_row("self", 0, "single", 1))
    rows.append(lead_row("self", 1, "single", -1))

    self_row = by_field(rare_cell_gap_table(rows, np.random.default_rng(0)))["self"]
    assert self_row["rare_gap"] == 0.5
    assert self_row["difference"] == 0.5


def verdict_row(field, kind, low, rare_low):
    """A rare_cell_gap_table row with only the fields the pass rule reads."""
    return {"field": field, "gap": kind, "low": low, "rare_low": rare_low}


# catches: a kind flagged when only 2 of 3 fields clear, and a field with no rows counted as
# clearing. Kind "a" clears both tests in self and heuristic but not styles; kind "b" clears both
# in self and heuristic and has no styles row. Neither may pass; kind "c" clears all three.
def test_verdict_needs_all_three_fields():
    table = [verdict_row("self", "a", 0.1, 0.1), verdict_row("heuristic", "a", 0.1, 0.1),
             verdict_row("styles", "a", -0.1, -0.1),
             verdict_row("self", "b", 0.1, 0.1), verdict_row("heuristic", "b", 0.1, 0.1),
             verdict_row("self", "c", 0.1, -0.1), verdict_row("heuristic", "c", 0.1, -0.1),
             verdict_row("styles", "c", 0.1, -0.1)]
    verdicts = rare_cell_verdicts(table)
    assert verdicts["a"] == {"weakness": False, "outright_error": False}
    assert verdicts["b"] == {"weakness": False, "outright_error": False}
    assert verdicts["c"] == {"weakness": True, "outright_error": False}


def calibration_row(field, deal, chosen_pattern, chosen_q, final_points):
    """A lead_row whose chosen move had Q chosen_q and whose game ended on final_points."""
    row = lead_row(field, deal, chosen_pattern, 0)
    row["chosen_q"] = chosen_q
    row["final_points"] = final_points
    return row


# catches: bias sign flipped (Q − points), and squared error taken after averaging (mean bias
# squared). Common pair leads guess exactly (error 0). Rare single leads miss by +3 and −1 points:
# bias (3 − 1) / 2 = +1, squared error (9 + 1) / 2 = 5; mean bias squared would give 1.
def test_calibration_rare_minus_common_known_answer():
    rows = []
    for deal in range(MIN_DECISIONS):
        rows.append(calibration_row("self", deal, "pair", 0, 0))
    rows.append(calibration_row("self", 0, "single", 0, 3))
    rows.append(calibration_row("self", 1, "single", 0, -1))

    measures = {}
    for row in rare_cell_calibration_table(rows, np.random.default_rng(0)):
        measures[row["measure"]] = row
    assert measures[BIAS]["rare"] == 1
    assert measures[BIAS]["difference"] == 1
    assert measures[SQUARED_ERROR]["rare"] == 5
    assert measures[SQUARED_ERROR]["difference"] == 5


def calibration_verdict_row(field, measure, low):
    """A rare_cell_calibration_table row with only the fields the pass rule reads."""
    return {"field": field, "measure": measure, "low": low}


# catches: R2 passed with 2 of 3 fields, and a bias row counted as a bigger miss. Squared error
# clears in self and heuristic only; styles clears on bias alone. That must not pass; adding a
# clearing styles squared-error row must.
def test_calibration_verdict_needs_squared_error_in_all_three_fields():
    table = [calibration_verdict_row("self", SQUARED_ERROR, 0.1),
             calibration_verdict_row("heuristic", SQUARED_ERROR, 0.1),
             calibration_verdict_row("styles", BIAS, 0.1),
             calibration_verdict_row("styles", SQUARED_ERROR, -0.1)]
    assert not calibration_verdict(table)
    table[3] = calibration_verdict_row("styles", SQUARED_ERROR, 0.1)
    assert calibration_verdict(table)
