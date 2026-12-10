"""Tests for scripts/error_tests/pattern_bias.py (T5, stage plan `specialist_analysis`, stage 4)."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from error_tests.common import FIELDS, GAP
from error_tests.pattern_bias import pattern_bias_rows, pattern_errors


# catches: the reference error not subtracted, or the wrong reference on a follow. Follow: pass error
# 1 - 0.5 = 0.5; the top-Q single (index 2, Q 0.8) has error 0 - 0.8 = -0.8; relative -1.3.
def test_pattern_errors_subtracts_the_pass_reference_on_follows():
    row = {"deal": 3, "leading": False, "move_patterns": ["pass", "single", "single"],
           "q_values": [0.5, 0.2, 0.8], "playout_values": [1, 2, 0]}
    records = pattern_errors([row])
    assert len(records) == 1
    assert records[0]["group"] == ("follow", "single")
    assert records[0]["value"] == pytest.approx(-1.3)


# catches: T5 rows typed as points gaps, which puts the points-gap axis label on the figure and
# per-hand columns in the csv (review M1/Q3 residual). Every field plays the same two follows.
def test_pattern_bias_rows_are_never_points_gaps():
    follows = []
    for deal in (1, 2):
        follows.append({"deal": deal, "leading": False, "move_patterns": ["pass", "single"],
                        "q_values": [0.5, 0.2], "playout_values": [1, 2]})
    joined_by_field = {}
    for field in FIELDS:
        joined_by_field[field] = follows
    table_rows = pattern_bias_rows(joined_by_field, np.random.default_rng(0))
    assert len(table_rows) > 0
    for row in table_rows:
        assert row["type"] != GAP
