"""Tests of how the per-config scores are read (scripts/read_config_scores.py), on hand-made rows."""

import random
import sys
from pathlib import Path

import pytest

# The tested script lives in scripts/, which pytest does not put on the path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from read_config_scores import (
    GREEDY,
    HEURISTIC,
    average_over_configs,
    paired_gaps,
    pick_yardstick,
    read_agent_scores,
)

RNG_SEED = 10


def test_each_config_counts_once_and_keeps_its_own_deals():
    """
    Catches: configs weighted by their number of deals (0.75 here), and deals redrawn from all configs
    together. Every deal within a config is equal, so redrawing inside a config changes nothing and
    the interval has no width; redrawing across configs would give it some.
    """
    average = average_over_configs(
        {"3p1d": [1.0, 1.0, 1.0], "8p2d": [0.0]}, random.Random(RNG_SEED))
    assert average == {"mean": 0.5, "low": 0.5, "high": 0.5}


def test_gaps_are_first_minus_second_on_the_same_deal(tmp_path):
    """Catches: a flipped sign, deals dropped to make two lists fit, and rows paired out of order."""
    assert paired_gaps([1.0, 0.0], [0.25, 0.5]) == [0.75, -0.5]
    with pytest.raises(ValueError, match="cannot pair"):
        paired_gaps([1.0, 0.0], [0.25])

    out_of_order = tmp_path / "scores.csv"
    out_of_order.write_text("deal_index,difference\n1,0.5\n0,0.25\n")
    with pytest.raises(ValueError, match="deal 1 at row 0"):
        read_agent_scores(out_of_order)


def test_heuristic_is_the_yardstick_only_when_its_interval_is_above_zero():
    """Catches: the rule reading the mean, not the low end of the interval."""
    assert pick_yardstick({"mean": 0.1, "low": 0.01, "high": 0.2}) == HEURISTIC
    assert pick_yardstick({"mean": 0.1, "low": -0.01, "high": 0.2}) == GREEDY
