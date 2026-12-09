"""
The points pick against the match pick at one decision (stage plan `specialist_levers`, stage 1).

The net picks the move with the most expected hand points. A seat that knew the match score
would pick the move with the highest chance of winning the match. For each candidate move we
have its finish-order counts from rollouts (rollouts.finish_order_counts); this module turns them
into both picks at a given score vector and prices the difference in match-win chance.

The rollouts of each move are split in two halves: one half chooses the picks, the other scores
them. Choosing and scoring on the same noisy counts would make the match pick look better than it
is (it would be picked partly for its lucky rollouts), and would count noise as disagreement.
"""

from match_aware.match_model import FIRST_PLACE_POINTS, SECOND_PLACE_POINTS, scores_after_hand

# Costs are reported in percentage points of match-win chance.
PERCENT = 100.0


def expected_points(counts, seat):
    """
    The seat's mean hand points over a move's rollouts.
    counts: Counter (first seat, second seat) -> rollouts, as finish_order_counts returns.
    """
    total_rollouts = sum(counts.values())
    total_points = 0
    for (first_seat, second_seat), rollouts in counts.items():
        if first_seat == seat:
            total_points = total_points + FIRST_PLACE_POINTS * rollouts
        elif second_seat == seat:
            total_points = total_points + SECOND_PLACE_POINTS * rollouts
    return total_points / total_rollouts


def match_win_chance(counts, seat, scores, table):
    """
    The seat's chance of winning the match if this hand ends as the counts say, from `scores`.
    counts: as in expected_points. scores: the score vector before this hand, by seat.
    table: match_win_table's output.
    Each finish order moves the scores; the table prices the new vector; the orders are weighted
    by how often the rollouts ended that way.
    """
    total_rollouts = sum(counts.values())
    weighted_chance = 0.0
    for (first_seat, second_seat), rollouts in counts.items():
        next_scores = scores_after_hand(scores, first_seat, second_seat)
        weighted_chance = weighted_chance + table[next_scores][seat] * rollouts
    return weighted_chance / total_rollouts


def best_index(values):
    """Index of the largest value; ties go to the earliest (the caller lists moves by Q, highest first)."""
    best = 0
    for index in range(1, len(values)):
        if values[index] > values[best]:
            best = index
    return best


def compare_picks(counts_choose, counts_score, seat, table, score_vectors):
    """
    Both picks and the cost of the points pick at each score vector.
    counts_choose, counts_score: lists with one Counter per candidate move (same order, highest
      Q first): the half of the rollouts that chooses, and the half that scores.
    seat: the net's seat. table: match_win_table's output.
    score_vectors: unfinished score tuples (keys of table) to price this decision at.
    Returns one dict per score vector: scores, points_pick, match_pick (move indices), disagree
      (bool), cost_pp = P(win | match pick) - P(win | points pick) on the scoring half, in
      percentage points (0 when the picks agree).
    """
    # The points pick does not depend on the score, so it is chosen once.
    points_on_choose = []
    for counts in counts_choose:
        points_on_choose.append(expected_points(counts, seat))
    points_pick = best_index(points_on_choose)

    rows = []
    for scores in score_vectors:
        wins_on_choose = []
        for counts in counts_choose:
            wins_on_choose.append(match_win_chance(counts, seat, scores, table))
        match_pick = best_index(wins_on_choose)

        # Price both picks on the rollouts that did not choose them.
        match_pick_win = match_win_chance(counts_score[match_pick], seat, scores, table)
        points_pick_win = match_win_chance(counts_score[points_pick], seat, scores, table)
        rows.append({
            "scores": scores,
            "points_pick": points_pick,
            "match_pick": match_pick,
            "disagree": match_pick != points_pick,
            "cost_pp": (match_pick_win - points_pick_win) * PERCENT,
        })
    return rows
