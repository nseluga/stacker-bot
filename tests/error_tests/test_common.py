"""Tests for scripts/error_tests/common.py (stage plan `specialist_analysis`, stage 4, behavior tests)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from error_tests.common import group_difference_with_bootstrap_ci, top_move_index

BOOTSTRAP_SEED = 0


# catches: the lowest Q picked, or keep ignored. Index 1 has the top Q but is not kept; 2 and 3 tie,
# and a tie goes to the lower index, as the net's own pick does.
def test_top_move_index_takes_highest_kept_q_lowest_index_on_tie():
    row = {"q_values": [0.1, 0.9, 0.5, 0.5]}

    def not_one(index):
        return index != 1

    assert top_move_index(row, not_one) == 2


# catches: per-deal means averaged instead of the pooled mean, or groups swapped. Group a: values 2, 4
# (deal 0) and 6 (deal 1), mean 4; group b: 1 and 1, mean 1; difference 3.
def test_group_difference_known_answer():
    rows = [{"deal": 0, "group": "a", "value": 2}, {"deal": 0, "group": "a", "value": 4},
            {"deal": 1, "group": "a", "value": 6}, {"deal": 0, "group": "b", "value": 1},
            {"deal": 1, "group": "b", "value": 1}]

    def group_of(row):
        return row["group"]

    def value_of(row):
        return row["value"]

    n_a, n_b, difference, low, high = group_difference_with_bootstrap_ci(
        rows, group_of, value_of, "a", "b", np.random.default_rng(BOOTSTRAP_SEED))
    assert (n_a, n_b) == (3, 2)
    assert difference == pytest.approx(3.0)
    assert low <= difference <= high
