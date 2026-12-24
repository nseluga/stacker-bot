"""Tests for scripts/error_tests/report.py verdicts and the pooled and per-hand rows of common.py."""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))

from error_tests.common import GAP, POOLED, RATE_DIFFERENCE, add_per_hand_columns, pooled_gap_rows
from error_tests.report import verdicts

BOOTSTRAP_SEED = 0


def gap_row(field, low, high=0.5):
    """A minimal gap table row of test "t", subset "s"."""
    return {"test": "t", "subset": "s", "field": field, "type": GAP, "x": None, "y": 100,
            "mean": (low + high) / 2, "low": low, "high": high}


# catches: a rate difference of a player group named like a field (the heuristic agent, before the
# rename) read as that field's points gap (review M2).
def test_rate_difference_never_reaches_verdicts():
    rate_row = {"test": "blocking", "subset": "pass rate near - far", "field": "heuristic",
                "type": RATE_DIFFERENCE, "x": 10, "y": 10, "mean": 0.3, "low": 0.1, "high": 0.5}
    assert verdicts([rate_row]) == []


# catches: the verdict read from the per-field count instead of the pooled CI. One field clears 0
# and the pooled row does not: field-specific; the pooled row clears 0: error.
def test_verdict_follows_pooled_ci():
    fields = [gap_row("self", 0.1), gap_row("heuristic", -0.1), gap_row("styles", -0.1)]
    assert verdicts(fields + [gap_row(POOLED, -0.01)])[0]["verdict"] == "field-specific"
    assert verdicts(fields + [gap_row(POOLED, 0.01)])[0]["verdict"] == "error"


# catches: pooled spots not pooled across fields, or the mean taken per field and then averaged.
# Self: values 1, 1, 1 (deal 0); heuristic: value 5 (deal 0). Pooled mean (1+1+1+5)/4 = 2, not 3.
def test_pooled_gap_known_answer():
    self_row = gap_row("self", 0.0)
    self_row["spot_values"] = [{"deal": 0, "value": 1}, {"deal": 0, "value": 1}, {"deal": 0, "value": 1}]
    heuristic_row = gap_row("heuristic", 0.0)
    heuristic_row["spot_values"] = [{"deal": 0, "value": 5}]
    pooled = pooled_gap_rows([self_row, heuristic_row], np.random.default_rng(BOOTSTRAP_SEED))
    assert len(pooled) == 1
    assert pooled[0]["field"] == POOLED
    assert pooled[0]["y"] == 4
    assert pooled[0]["mean"] == 2


# catches: the per-hand scaling inverted (seat-hands / spots) or the CI high not scaled. 100 spots
# over 400 seat-hands = 0.25 spots per hand; high 0.5 -> 0.125 points per hand.
def test_per_hand_columns_scale_by_spots_per_hand():
    row = gap_row("self", -0.1, high=0.5)
    add_per_hand_columns([row], {"self": 400})
    assert row["spots_per_hand"] == 0.25
    assert row["high_per_hand"] == 0.125
    assert row["small_n"] is False
