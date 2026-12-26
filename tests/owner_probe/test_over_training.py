"""Tests for scripts/owner_probe/over_training.py (`specialist_arms`, side check after step 2)."""

import pathlib
import sys

import numpy as np
import pytest

# The research scripts are not a package install, so put scripts/ on the path.
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2] / "scripts"))

from owner_probe.over_training import gain, longer_training_helps


def test_gain_is_above_zero_when_the_net_knows_more():
    """Catches: the two nets swapped, which would turn every result around."""
    # Four positions in two deals, two hidden cards each. The net loses 1.0 per position and the
    # compared net 1.5, so the net is ahead by 0.5 / 2 = 0.25 per card in every resample.
    row_deals = np.array([0, 0, 1, 1])
    cards = np.full(4, 2.0)
    correct = np.ones(4)
    result = gain((np.full(4, 1.0), correct, cards), (np.full(4, 1.5), correct, cards), row_deals)
    assert result["mean"] == pytest.approx(0.25)
    assert result["low"] == pytest.approx(0.25)
    assert result["high"] == pytest.approx(0.25)


def test_longer_training_must_clear_both_the_interval_and_the_wobble():
    """Catches: judging by the mean alone, and dropping the sign of a wobble below 0."""
    small_wobble = {"a": {"mean": -0.001}}
    large_wobble = {"a": {"mean": -0.004}}
    clear_gain = {"480M minus 120M": {"mean": 0.003, "low": 0.001, "high": 0.005}}
    unclear_gain = {"480M minus 120M": {"mean": 0.003, "low": -0.001, "high": 0.007}}
    assert longer_training_helps(clear_gain, small_wobble)
    assert not longer_training_helps(clear_gain, large_wobble)
    assert not longer_training_helps(unclear_gain, small_wobble)
