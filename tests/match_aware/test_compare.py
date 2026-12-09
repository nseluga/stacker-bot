"""Tests for scripts/match_aware/compare.py (stage plan `specialist_levers`, stage 1)."""

import random
from collections import Counter

from match_aware.compare import compare_picks
from match_aware.match_model import final_win_shares, match_win_table, POINTS_TO_WIN, SCORE_CAP

NET_SEAT = 0
# Net at 4, nobody else above 3: 1st place (+2) ends the match at 6 alone.
TWO_POINTS_WIN = (4, 3, 1, 1)
# Move A: always 2nd behind seat 1 (1 point, scores tie 5-5 with seat 1 next).
SURE_SECOND = Counter({(1, 0): 20})
# Move B: 1st 9 times in 20 (+2, match won), out 11 times (0); 0.9 points, fewer than A.
GAMBLE_FOR_FIRST = Counter({(0, 1): 9, (1, 2): 11})
RANDOM_MOVES = 3
RANDOM_ROLLOUTS = 16
TEST_SEED = 22


# catches: swapped or misindexed outcomes (first and second read the wrong way round, the wrong
# seat's win chance, the score applied before or after the wrong hand) and a swapped pick.
def test_gamble_is_the_match_pick_and_safe_second_the_points_pick():
    table = match_win_table()
    moves = [SURE_SECOND, GAMBLE_FOR_FIRST]
    rows = compare_picks(moves, moves, NET_SEAT, table, [TWO_POINTS_WIN])
    assert rows[0]["points_pick"] == 0
    assert rows[0]["match_pick"] == 1
    assert rows[0]["disagree"]
    assert rows[0]["cost_pp"] > 0


def random_counts(rng):
    """Finish-order counts with random weights over all 12 orders, for one move."""
    counts = Counter()
    for rollout_index in range(RANDOM_ROLLOUTS):
        first_seat, second_seat = rng.sample(range(4), 2)
        counts[(first_seat, second_seat)] = counts[(first_seat, second_seat)] + 1
    return counts


# catches: an argmin in place of the argmax, a flipped cost sign, or a cost priced on the wrong
# move. With the same rollouts choosing and scoring, the match pick has the highest win chance,
# so the cost is never negative, and it is exactly 0 when the picks agree.
def test_cost_is_never_negative_when_the_same_rollouts_choose_and_score():
    rng = random.Random(TEST_SEED)
    table = match_win_table()
    unfinished = []
    for scores in table:
        if final_win_shares(scores, POINTS_TO_WIN, SCORE_CAP) is None:
            unfinished.append(scores)

    for trial in range(20):
        moves = []
        for move_index in range(RANDOM_MOVES):
            moves.append(random_counts(rng))
        for row in compare_picks(moves, moves, NET_SEAT, table, unfinished):
            assert row["cost_pp"] >= 0
            if not row["disagree"]:
                assert row["cost_pp"] == 0
