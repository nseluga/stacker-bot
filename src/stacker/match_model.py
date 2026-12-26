"""
The match around a hand (stage plan `specialist_levers`, stage 1: the match-aware check).

A match is a run of 4-player hands. Each hand pays 2 points to the seat that goes out first, 1 to
the second and 0 to the other two (plan §2). The match ends once the top score is at least 6 and
one seat alone holds it; seats tied at the top play on (the stackerbot.org server's rule; the plan
says only "match to 6").

The net is trained to maximize hand points and never sees the match score. To price a hand's
outcome in match wins instead, this module models the rest of the match with equal-skill players:
every one of the 12 finish orders (which seat is 1st, which is 2nd) is equally likely in every
future hand. P(win the match) from a score vector then follows by recursion over the next hand.

The match rules live only here. The match-aware check (scripts/match_aware) imports them, and the
match-aware training arm (stage plan `specialist_arms`, step 3) must too, so that a net is trained
and tested under the same rules.
"""

# Four seats; a hand pays the 1st seat 2 points and the 2nd seat 1 point.
NUM_SEATS = 4
FIRST_PLACE_POINTS = 2
SECOND_PLACE_POINTS = 1
POINTS_TO_WIN = 6
# Seats tied at the top play on, so in principle scores never stop growing. Past this score a tied
# match is ended with the tied seats splitting the win evenly; reaching it is rare (every hand
# hands out 3 points, so a tie at 10 or more needs several tied hands in a row).
SCORE_CAP = 10
START_SCORES = (0, 0, 0, 0)


def finish_orders():
    """
    Every (first seat, second seat) pair of a 4-seat hand: 12 ordered pairs of distinct seats.
    """
    orders = []
    for first_seat in range(NUM_SEATS):
        for second_seat in range(NUM_SEATS):
            if first_seat != second_seat:
                orders.append((first_seat, second_seat))
    return orders


def scores_after_hand(scores, first_seat, second_seat):
    """
    The score vector after one hand. scores: tuple of NUM_SEATS ints.
    """
    new_scores = list(scores)
    new_scores[first_seat] = new_scores[first_seat] + FIRST_PLACE_POINTS
    new_scores[second_seat] = new_scores[second_seat] + SECOND_PLACE_POINTS
    return tuple(new_scores)


def final_win_shares(scores, points_to_win, score_cap):
    """
    The win share of each seat if the match is over at these scores, else None.
    Over: the top score reaches points_to_win with one seat alone on top (that seat gets 1.0), or
    the top score reaches score_cap (the seats tied at the top split 1.0 evenly).
    """
    top_score = max(scores)
    leaders = []
    for seat in range(NUM_SEATS):
        if scores[seat] == top_score:
            leaders.append(seat)

    if top_score < points_to_win:
        return None
    if len(leaders) > 1 and top_score < score_cap:
        return None

    shares = []
    for seat in range(NUM_SEATS):
        if seat in leaders:
            shares.append(1.0 / len(leaders))
        else:
            shares.append(0.0)
    return tuple(shares)


def match_win_table(points_to_win=POINTS_TO_WIN, score_cap=SCORE_CAP):
    """
    P(each seat wins the match) at every score vector a match can reach from START_SCORES.
    points_to_win, score_cap: the end rule above.
    Returns a dict: score tuple -> tuple of NUM_SEATS win chances (summing to 1), finished matches
    included.

    How: every hand adds 3 points in total, so scores only grow and no vector repeats. The win
    chances at a vector are the average, over the 12 equally likely finish orders, of the chances
    at the vector that order leads to. A depth-first pass fills the table from the finished
    vectors back toward the start, each vector computed once.
    """
    orders = finish_orders()
    table = {}

    def win_chances(scores):
        if scores in table:
            return table[scores]

        finished = final_win_shares(scores, points_to_win, score_cap)
        if finished is not None:
            table[scores] = finished
            return finished

        # Average the next vector's chances over the 12 finish orders, each 1/12.
        totals = [0.0] * NUM_SEATS
        for first_seat, second_seat in orders:
            next_chances = win_chances(scores_after_hand(scores, first_seat, second_seat))
            for seat in range(NUM_SEATS):
                totals[seat] = totals[seat] + next_chances[seat]
        chances = []
        for seat in range(NUM_SEATS):
            chances.append(totals[seat] / len(orders))
        table[scores] = tuple(chances)
        return table[scores]

    win_chances(START_SCORES)
    return table


def score_visits(table, points_to_win=POINTS_TO_WIN, score_cap=SCORE_CAP):
    """
    The expected number of hands played at each unfinished score vector, in one match from
    START_SCORES under the same equal-skill model as match_win_table.
    table: match_win_table's output (its keys are every reachable vector).
    Returns a dict: score tuple -> expected hands played there (= the chance a match reaches it,
    since no vector is reached twice). The values sum to the expected match length in hands.

    How: every hand adds 3 points in total, so walking the vectors in order of their point total
    sees each vector only after every vector that leads to it. Each unfinished vector passes its
    reach chance on to its 12 next vectors, 1/12 each.
    """
    orders = finish_orders()

    # Every reachable vector, ordered by its point total (the number of hands played so far).
    vectors_by_total = sorted(table, key=sum)

    reach = {}
    reach[START_SCORES] = 1.0
    visits = {}
    for scores in vectors_by_total:
        if scores not in reach:
            continue
        if final_win_shares(scores, points_to_win, score_cap) is not None:
            continue

        # A hand is played here; its 12 results share this vector's reach chance evenly.
        visits[scores] = reach[scores]
        for first_seat, second_seat in orders:
            next_scores = scores_after_hand(scores, first_seat, second_seat)
            if next_scores not in reach:
                reach[next_scores] = 0.0
            reach[next_scores] = reach[next_scores] + reach[scores] / len(orders)
    return visits
