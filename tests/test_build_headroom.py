"""Tests for scripts/build_headroom.py (stage plan `specialist_analysis`, headroom H3)."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from build_headroom import ALL_BINS, PER_DECISION, PER_HAND, headroom_table


# catches: headroom taken against the highest-Q move instead of the move played, its sign flipped,
# or a hand with no choice decision dropped instead of counted as 0. 5 deals x 2 seats = 10 hands,
# one per decile (Q = 10 * seat + deal). Hand (0, 0) has playouts [0, 2, 1] with move 2 played while
# the net's Q prefers move 1: headroom 1, not 0. Hands on seat 1 make no choice: headroom 0 each.
def test_headroom_is_best_minus_played():
    decision_rows = []
    for deal in range(5):
        for seat in range(2):
            decision_rows.append({"deal": deal, "seat": seat, "turn_index": 0, "chosen_q": float(10 * seat + deal)})

    playout_rows = [{"field": "self", "deal": 0, "seat": 0, "chosen_index": 2, "playout_values": [0, 2, 1],
                     "q_values": [0.1, 0.9, 0.5]},
                    {"field": "self", "deal": 0, "seat": 0, "chosen_index": 0, "playout_values": [1, 0],
                     "q_values": [0.9, 0.1]}]
    for deal in range(1, 5):
        playout_rows.append({"field": "self", "deal": deal, "seat": 0, "chosen_index": 0, "playout_values": [1, 1],
                             "q_values": [0.9, 0.1]})

    table = headroom_table(playout_rows, decision_rows, np.random.default_rng(0))
    values = {}
    for row in table:
        values[(row["measure"], row["bin"])] = (row["n"], row["value"])
    assert values[(PER_DECISION, ALL_BINS)] == (6, 1 / 6)
    assert values[(PER_HAND, "01")] == (1, 1.0)
    assert values[(PER_HAND, "06")] == (1, 0.0)
    assert values[(PER_HAND, ALL_BINS)] == (10, 0.1)
