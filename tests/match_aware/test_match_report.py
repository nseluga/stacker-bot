"""Tests for scripts/match_aware/report.py (stage plan `specialist_levers`, stage 1, piece 6b)."""

import pytest
from match_aware.compare import compare_picks
from match_aware.match_model import match_win_table
from match_aware.report import (GO, INCONCLUSIVE, PARK, bracket_verdict, counter_of, match_cost_summary,
                                 pooled_rows)

NET_SEAT = 0
TWO_POINTS_WIN = (4, 3, 1, 1)
# Move A: sure 2nd behind seat 1. Move B: 1st 9 in 20, out 11 in 20 (as in test_compare).
SURE_SECOND = [[1, 0, 20]]
GAMBLE_FOR_FIRST = [[0, 1, 9], [1, 2, 11]]
# One vector only, with a made-up visit weight, so the expected sum has a single term.
ONE_VECTOR_VISITS = 0.5
EVERY = 8
# Two deals played, only deal 0 has a sampled decision: deal 1 must still count, as zero.
DEAL_COUNT = 2


# catches: a wrong sampling scale (× K missing), a wrong seat divisor (÷ 4), a wrong visit
# weighting, or deals without a sampled decision dropped from the mean.
def test_one_decision_at_one_vector_gives_the_known_cost_per_match():
    table = match_win_table()
    visits = {TWO_POINTS_WIN: ONE_VECTOR_VISITS}
    row = {"deal": 0, "seat": NET_SEAT,
           "counts_choose": [SURE_SECOND, GAMBLE_FOR_FIRST],
           "counts_score": [SURE_SECOND, GAMBLE_FOR_FIRST]}

    moves = [counter_of(SURE_SECOND), counter_of(GAMBLE_FOR_FIRST)]
    decision_cost = compare_picks(moves, moves, NET_SEAT, table, [TWO_POINTS_WIN])[0]["cost_pp"]
    expected = ONE_VECTOR_VISITS * decision_cost * EVERY / 4 / DEAL_COUNT

    summary, by_vector = match_cost_summary([row], table, visits, EVERY, DEAL_COUNT)
    assert decision_cost > 10
    assert summary["cost_per_match_pp"]["value"] == pytest.approx(expected)


# catches: pooling that overwrites a finish order seen in both halves instead of adding it.
def test_pooled_rows_add_both_halves():
    row = {"deal": 0, "seat": NET_SEAT,
           "counts_choose": [SURE_SECOND, GAMBLE_FOR_FIRST],
           "counts_score": [SURE_SECOND, [[0, 1, 1]]]}
    pooled = pooled_rows([row])[0]
    assert counter_of(pooled["counts_choose"][0])[(1, 0)] == 40
    assert counter_of(pooled["counts_score"][1])[(0, 1)] == 10


# catches: the bounds swapped in the bracket rule (park read off the held-out side, or go off the
# in-sample side), which turns noise into a verdict.
def test_bracket_verdict_reads_park_off_the_upper_bound_and_go_off_the_lower():
    def bounds(ci_low, ci_high):
        return {"cost_per_match_pp": {"value": (ci_low + ci_high) / 2, "ci_low": ci_low, "ci_high": ci_high}}
    # The probe at R = 32: held-out -15.4 to 0.27, in-sample 0.67 to 11.2.
    assert bracket_verdict(bounds(-15.4, 0.27), bounds(0.67, 11.2)) == INCONCLUSIVE
    assert bracket_verdict(bounds(-3.0, 0.2), bounds(-1.0, 0.5)) == PARK
    assert bracket_verdict(bounds(1.5, 4.0), bounds(2.0, 6.0)) == GO
