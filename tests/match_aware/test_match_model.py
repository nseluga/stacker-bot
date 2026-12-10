"""Tests for scripts/match_aware/match_model.py (stage plan `specialist_levers`, stage 1)."""

import random

import pytest
from match_aware.match_model import START_SCORES, match_win_table, score_visits

# Floating sums of 12-way averages drift by far less than this.
TOLERANCE = 1e-9


# catches: lost or double-counted probability in the recursion (a missing finish order, a wrong
# divisor, a tie split that does not sum to 1), and a seat-asymmetric transition.
def test_win_chances_sum_to_one_and_start_is_even():
    table = match_win_table()
    for scores in table:
        assert sum(table[scores]) == pytest.approx(1.0, abs=TOLERANCE)
    for chance in table[START_SCORES]:
        assert chance == pytest.approx(0.25, abs=TOLERANCE)


# Matches simulated for the length check; the mean's standard error is about 0.3% of the mean.
SIMULATED_MATCHES = 20000
SIMULATION_SEED = 22
LENGTH_TOLERANCE = 0.02
# The match rule, restated here rather than imported from match_model.
SEATS = 4
WIN_SCORE = 6
TIE_CAP = 10
FIRST_POINTS = 2
SECOND_POINTS = 1


def simulated_match_length(rng):
    """
    Plays one equal-skill match by random draws and returns its number of hands. The end rule is
    written out again here (not imported), so a wrong rule in match_model shows up as a mismatch.
    """
    scores = [0] * SEATS
    hands = 0
    while True:
        top_score = max(scores)
        if top_score >= TIE_CAP:
            return hands
        if top_score >= WIN_SCORE and scores.count(top_score) == 1:
            return hands
        first_seat, second_seat = rng.sample(range(SEATS), 2)
        scores[first_seat] = scores[first_seat] + FIRST_POINTS
        scores[second_seat] = scores[second_seat] + SECOND_POINTS
        hands = hands + 1


# catches: a wrong transition (reach not split 1/12, a vector visited out of order) or a wrong
# end rule (playing on after a unique leader at 6, or stopping on a tie) in score_visits.
def test_total_visits_equal_simulated_match_length():
    rng = random.Random(SIMULATION_SEED)
    total_hands = 0
    for match_index in range(SIMULATED_MATCHES):
        total_hands = total_hands + simulated_match_length(rng)
    simulated_mean = total_hands / SIMULATED_MATCHES

    visits = score_visits(match_win_table())
    expected_length = sum(visits.values())
    assert expected_length == pytest.approx(simulated_mean, rel=LENGTH_TOLERANCE)
