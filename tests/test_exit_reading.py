"""
Tests of how the ExIt arm is read (scripts/exit_reading.py, scripts/mistake_replay/exit_followup.py).
"""

import sys
from pathlib import Path

import pytest

# The tested scripts live in scripts/, which pytest does not put on the path.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from exit_reading import (
    FOUR_TABLES,
    NOT_PROMISING,
    PROMISING,
    TABLE_FILE_PARTS,
    UNCLEAR,
    read_verdict,
)
from mistake_replay.exit_followup import gap_error, value_of_pick


def gaps_with(average_low, failed_tables):
    """
    Gaps as read_verdict takes them. average_low: the low end of the four-table interval.
    failed_tables: the tables whose whole interval is below the fail bar.
    """
    gap_by_table = {FOUR_TABLES: {"mean": 0.0, "low": average_low, "high": 0.05}}
    for table in TABLE_FILE_PARTS:
        if table in failed_tables:
            gap_by_table[table] = {"mean": -0.04, "low": -0.05, "high": -0.03}
        else:
            # The mean is below the bar but the interval is not, so this table must not fail.
            gap_by_table[table] = {"mean": -0.021, "low": -0.05, "high": 0.01}
    return gap_by_table


def test_verdict_follows_the_rule_set_before_the_run():
    """
    Catches: reading the average's mean and not its interval, failing a table by its mean, counting a
    fail on greedy alone against the arm, and letting greedy excuse a fail on another table.
    """
    assert read_verdict(gaps_with(0.001, [])) == PROMISING
    assert read_verdict(gaps_with(-0.001, [])) == NOT_PROMISING
    assert read_verdict(gaps_with(0.001, ["greedy"])) == UNCLEAR
    assert read_verdict(gaps_with(0.001, ["greedy", "heuristic"])) == NOT_PROMISING


def test_a_net_is_compared_on_the_saved_moves_only():
    """
    Catches: mixing up a move's place among the legal moves with its place among the saved ones, and
    pricing a pick that was never played out.
    """
    # Four legal moves. The saved ones are legal moves 3, 0 and 1, worth 1.0, 0.5 and 0.0 points.
    saved_indices = [3, 0, 1]
    mean_values = [1.0, 0.5, 0.0]

    # The net likes legal move 0 best, the second saved move.
    assert value_of_pick([0.9, 0.1, 0.2, 0.7], saved_indices, mean_values) == 0.5
    # Legal move 2 was never played out.
    assert value_of_pick([0.1, 0.1, 0.9, 0.7], saved_indices, mean_values) is None
    # Predicted gaps from the first saved move: +0.2 and -0.6. Re-dealt gaps: -0.5 and -1.0.
    # Squared errors 0.49 and 0.16, mean 0.325.
    assert gap_error([0.9, 0.1, 0.2, 0.7], saved_indices, mean_values) == pytest.approx(0.325)
