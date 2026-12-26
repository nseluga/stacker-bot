"""Tests for src/stacker/match_model.py (stage plan `specialist_levers`, stage 1)."""

import random

import pytest

from stacker.match_model import (
    ELO_TARGET_SCALE,
    START_SCORES,
    WIN_TARGET_SCALE,
    match_elo_table,
    match_targets,
    match_win_table,
    score_visits,
    site_elo_change,
)
from stacker.net import OUTPUT_ELO, OUTPUT_POINTS, OUTPUT_WIN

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


def simulated_match(start_scores, rng):
    """
    Plays one equal-skill match from start_scores by random draws. Returns (hands played, final scores).
    The end rule is written out again here (not imported), so a wrong rule in match_model shows up as
    a mismatch.
    """
    scores = list(start_scores)
    hands = 0
    while True:
        top_score = max(scores)
        if top_score >= TIE_CAP:
            return hands, tuple(scores)
        if top_score >= WIN_SCORE and scores.count(top_score) == 1:
            return hands, tuple(scores)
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
        hands, final_scores = simulated_match(START_SCORES, rng)
        total_hands = total_hands + hands
    simulated_mean = total_hands / SIMULATED_MATCHES

    visits = score_visits(match_win_table())
    expected_length = sum(visits.values())
    assert expected_length == pytest.approx(simulated_mean, rel=LENGTH_TOLERANCE)


# Rating changes the site's own rateMatch gives for these final scores (web/server/leaderboard.js, main
# at d7c5be8, run in Node). A plain finish, a three-way tie for 2nd, and two seats that never scored.
SITE_CHANGES = {
    (6, 4, 2, 0): (6.2667, 2.0111, -1.7778, -6.5),
    (6, 5, 5, 5): (4.3636, -1.4545, -1.4545, -1.4545),
    (6, 3, 0, 0): (7.1111, 2.7222, -4.9167, -4.9167),
}
ROUNDED_TO = 1e-4


# catches: places or points left out, ties not sharing their places, two scoreless seats not splitting
# evenly, and going back to the site's older rule (+16, 0, -5, -11).
def test_site_elo_change_matches_the_site():
    for final_scores, site_changes in SITE_CHANGES.items():
        for seat in range(SEATS):
            assert site_elo_change(final_scores, seat) == pytest.approx(site_changes[seat], abs=ROUNDED_TO)


# An uneven score, so a seat mix-up shows. The mean of 20,000 simulated changes is off by about 0.03.
UNEVEN_SCORES = (4, 3, 1, 1)
ELO_TOLERANCE = 0.12


# catches: a wrong average over the next hand, seats mixed up, or a finished match valued as unfinished.
def test_elo_table_equals_simulated_matches():
    rng = random.Random(SIMULATION_SEED)
    totals = [0.0] * SEATS
    for match_index in range(SIMULATED_MATCHES):
        hands, final_scores = simulated_match(UNEVEN_SCORES, rng)
        for seat in range(SEATS):
            totals[seat] = totals[seat] + site_elo_change(final_scores, seat)

    expected_changes = match_elo_table(match_win_table())[UNEVEN_SCORES]
    for seat in range(SEATS):
        assert expected_changes[seat] == pytest.approx(totals[seat] / SIMULATED_MATCHES, abs=ELO_TOLERANCE)


# One match, hand by hand: the points each seat got. It ends 6-4-2-0, a finish in SITE_CHANGES.
MATCH_HANDS = ((2, 1, 0, 0), (0, 2, 1, 0), (2, 1, 0, 0), (2, 0, 1, 0))
MATCH_FINAL_SCORES = (6, 4, 2, 0)
# Seat 0 went from an even 1 in 4 chance to a won match, the others from 1 in 4 to a lost one.
MATCH_WIN_CHANGES = (0.75, -0.25, -0.25, -0.25)


# catches: before and after swapped, a seat given another seat's change, a swapped or missing multiplier.
# Each hand's "after" is the next hand's "before", so over a match only the start and the end are left:
# the sums are the site's own rating change and the match result.
def test_targets_of_a_whole_match_add_up_to_its_result():
    win_table = match_win_table()
    elo_table = match_elo_table(win_table)
    scores = START_SCORES
    point_sums = [0.0] * SEATS
    elo_sums = [0.0] * SEATS
    win_sums = [0.0] * SEATS
    for hand_points in MATCH_HANDS:
        targets = match_targets(scores, hand_points, win_table, elo_table)
        next_scores = []
        for seat in range(SEATS):
            point_sums[seat] = point_sums[seat] + targets[seat][OUTPUT_POINTS]
            elo_sums[seat] = elo_sums[seat] + targets[seat][OUTPUT_ELO]
            win_sums[seat] = win_sums[seat] + targets[seat][OUTPUT_WIN]
            next_scores.append(scores[seat] + hand_points[seat])
        scores = tuple(next_scores)

    assert tuple(point_sums) == MATCH_FINAL_SCORES
    for seat in range(SEATS):
        elo_change = elo_sums[seat] / ELO_TARGET_SCALE
        assert elo_change == pytest.approx(SITE_CHANGES[MATCH_FINAL_SCORES][seat], abs=ROUNDED_TO)
        assert win_sums[seat] / WIN_TARGET_SCALE == pytest.approx(MATCH_WIN_CHANGES[seat], abs=TOLERANCE)
