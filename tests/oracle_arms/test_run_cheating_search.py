"""Tests for scripts/oracle_arms/run_cheating_search.py (stage plan `specialist_levers`, stage 2c, piece 8)."""

import pytest

from oracle_arms.run_cheating_search import INCONCLUSIVE, LARGE, SMALL, cheating_summary

TOLERANCE = 1e-12


def records(gaps, searched_turns, overrides):
    """Deal records from three parallel lists."""
    built = []
    for index in range(len(gaps)):
        built.append({"gap": gaps[index], "searched_turns": searched_turns[index], "overrides": overrides[index]})
    return built


# catches: a flipped gap sign or reading, per-deal averaging of the override rate (would give
# (1/1 + 0/9) / 2 = 0.5, not 1/10), and the reading thresholds swapped.
def test_cheating_summary_known_answer():
    summary = cheating_summary(records([0.1, 0.1, 0.1], [1, 9, 0], [1, 0, 0]))
    assert summary["gap"] == pytest.approx(0.1, abs=TOLERANCE)
    assert summary["gap_low"] == pytest.approx(0.1, abs=TOLERANCE)
    assert summary["override_rate"] == pytest.approx(0.1, abs=TOLERANCE)
    assert summary["reading"] == LARGE

    assert cheating_summary(records([0.0, 0.0], [1, 1], [0, 0]))["reading"] == SMALL
    assert cheating_summary(records([0.0, 0.1], [1, 1], [0, 0]))["reading"] == INCONCLUSIVE
