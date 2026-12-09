"""Tests for scripts/error_tests/pattern_bias.py (T5, stage plan `specialist_analysis`, stage 4)."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from error_tests.pattern_bias import pattern_errors


# catches: the reference error not subtracted, or the wrong reference on a follow. Follow: pass error
# 1 - 0.5 = 0.5; the top-Q single (index 2, Q 0.8) has error 0 - 0.8 = -0.8; relative -1.3.
def test_pattern_errors_subtracts_the_pass_reference_on_follows():
    row = {"deal": 3, "leading": False, "move_patterns": ["pass", "single", "single"],
           "q_values": [0.5, 0.2, 0.8], "playout_values": [1, 2, 0]}
    records = pattern_errors([row])
    assert len(records) == 1
    assert records[0]["group"] == ("follow", "single")
    assert records[0]["value"] == pytest.approx(-1.3)
