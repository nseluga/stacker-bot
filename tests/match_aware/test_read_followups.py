"""Test of read_followups.py: the rise at the last checkpoint, on hand-made gaps."""

import random
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from match_aware.read_followups import rise_at_last_checkpoint

# The gap in every match of each checkpoint, in turn order. All three differ, so a match put under the
# wrong checkpoint changes the answer.
GAP_AT_24M = 0.1
GAP_AT_28M = 0.3
GAP_AT_32M = 0.7
ROUNDS = 20


def test_rise_is_last_checkpoint_minus_earlier_ones():
    """Catches: a reversed difference, or matches put under the wrong checkpoint."""
    match_gaps = []
    for _ in range(ROUNDS):
        match_gaps.extend([GAP_AT_24M, GAP_AT_28M, GAP_AT_32M])

    rise = rise_at_last_checkpoint(match_gaps, random.Random(0))

    # 0.7 minus the average of 0.1 and 0.3.
    assert rise["mean"] == pytest.approx(0.5)
    assert 0.4 < rise["low"] <= rise["mean"] <= rise["high"] < 0.6
