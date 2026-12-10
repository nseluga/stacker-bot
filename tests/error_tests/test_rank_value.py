"""Tests for scripts/error_tests/rank_value.py (stage plan `specialist_analysis`, stage 3 piece 5)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from error_tests.rank_value import ALL_BINS, DEEP_RANKS, rank_value_table


# catches: ranks read from the wrong end (rank 1 taken as the lowest Q), the gap's sign flipped, or
# ranks past 8 not pooled. Q = [0.1, 0.9, 0.5] ranks the moves [3, 1, 2]; playouts [2, 0, 1] give
# rank 2 a gap of +1 and rank 3 a gap of +2. A 10-move decision with playouts 0 except rank 1 (= 1)
# puts its ranks 9 and 10 into DEEP_RANKS with a gap of -1 each.
def test_gap_is_rank_r_minus_rank_one():
    ten_ranks = list(range(1, 11))
    ten_playouts = [1] + [0] * 9
    playout_rows = [{"field": "self", "deal": 0, "legal_moves": 3, "net_rank": [3, 1, 2], "playout_values": [2, 0, 1]},
                    {"field": "self", "deal": 1, "legal_moves": 10, "net_rank": ten_ranks,
                     "playout_values": ten_playouts}]

    table = rank_value_table(playout_rows, np.random.default_rng(0))
    values = {}
    for row in table:
        values[(row["legal_bin"], row["rank"])] = (row["n"], row["value"])
    assert values[("3-4", "02")] == (1, 1.0)
    assert values[("3-4", "03")] == (1, 2.0)
    assert values[(ALL_BINS, "02")] == (2, 0.0)
    assert values[("9-16", DEEP_RANKS)] == (2, -1.0)
