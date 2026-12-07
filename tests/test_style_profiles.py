"""Tests for stacker.style_profiles (stage plan `specialist_analysis`, stage 2)."""

import pytest

from stacker.style_profiles import pattern_label


def shape(kind, group_size, num_ranks):
    """A minimal decision-table row holding only the pattern fields."""
    return {"kind": kind, "group_size": group_size, "num_ranks": num_ranks}


# catches: a multi-run labelled run, a triple labelled pair, a bomb labelled set.
def test_every_shape_in_the_tables_gets_its_label():
    expected_labels = [
        (shape("pass", None, None), "pass"),
        (shape("set", 1, 1), "single"),
        (shape("set", 2, 1), "pair"),
        (shape("set", 3, 1), "triple"),
        (shape("run", 1, 5), "run"),
        (shape("run", 2, 3), "multi-run"),
        (shape("run", 3, 3), "multi-run"),
        (shape("bomb", 4, 1), "bomb"),
    ]
    for row, label in expected_labels:
        assert pattern_label(row) == label, row


# catches: an odd shape silently counted as a single or a pair.
def test_unknown_shape_raises():
    with pytest.raises(ValueError):
        pattern_label(shape("set", 4, 1))
