"""Tests for scripts/error_tests/error_cells.py (stage plan `specialist_analysis`, stage 3 piece 6)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from error_tests.error_cells import ERROR, MIN_DECISIONS, ONE_FIELD, PASS_SWAP, RUNNER_UP, error_cell_table, gap_rows


def follow_row(field, deal, patterns, net_rank, chosen_index, playout_values, leading=False):
    """A playout row on seat 0 with 10 cards left and every rival on 10: cell (side, "9-13", "9-13", pattern)."""
    return {"field": field, "deal": deal, "seat": 0, "turn_index": 0, "leading": leading, "own_cards_left": 10,
            "cards_left_0": 10, "cards_left_1": 10, "cards_left_2": 10, "cards_left_3": 10,
            "move_patterns": patterns, "net_rank": net_rank, "chosen_index": chosen_index,
            "playout_values": playout_values}


# catches: the pass swap built against the wrong move (pass taken as the rank-2 move, the best
# non-pass by playout instead of the net's top-ranked one, or a swap made on a lead), or its sign
# flipped. Played: pass 1 − pair 0 = +1 (rank 2 is the single, +2). Passed: the net's top non-pass
# is the single (rank 2): 0 − 1 = −1; the pair plays out best (+1) but is ranked last.
def test_pass_swap_is_alternative_minus_chosen():
    played = follow_row("self", 0, ["pair", "single", "pass"], [1, 2, 3], 0, [0, 2, 1])
    passed = follow_row("self", 0, ["pair", "single", "pass"], [3, 2, 1], 2, [2, 0, 1])
    lead = follow_row("self", 0, ["pair", "single"], [1, 2], 0, [0, 1], leading=True)
    assert gap_rows(played) == [(RUNNER_UP, 2), (PASS_SWAP, 1)]
    assert gap_rows(passed) == [(RUNNER_UP, -1), (PASS_SWAP, -1)]
    assert gap_rows(lead) == [(RUNNER_UP, 1)]


# catches: a cell flagged as an error when it clears 0 in one field only. The pair-on-follow cell
# gains +1 in both fields (ERROR); the single-on-follow cell gains +1 vs nets but 0 vs heuristics
# (ONE_FIELD). Leads, one move each and no pass, give RUNNER_UP rows only.
def test_error_flag_needs_both_fields():
    rows = []
    for deal in range(MIN_DECISIONS):
        for field in ["self", "heuristic"]:
            rows.append(follow_row(field, deal, ["pair", "pass"], [1, 2], 0, [0, 1]))
            if field == "self":
                single_values = [0, 1]
            else:
                single_values = [0, 0]
            rows.append(follow_row(field, deal, ["single", "pass"], [1, 2], 0, single_values))

    flags = {}
    for row in error_cell_table(rows, np.random.default_rng(0)):
        if row["gap"] == PASS_SWAP:
            flags[(row["field"], row["pattern"])] = row["flag"]
    assert flags[("self", "pair")] == ERROR
    assert flags[("heuristic", "pair")] == ERROR
    assert flags[("self", "single")] == ONE_FIELD
