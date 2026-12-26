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
The expected change in stackerbot.org rating (Elo) follows the same way, from the site's rating rule.

match_targets turns one hand into what the match-aware net learns from: each seat's points, and how
much the hand changed its expected rating and its win chance.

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

# stackerbot.org's rating rule since season 2: rateMatch in web/server/leaderboard.js on main (d7c5be8,
# 2026-12-25; the web/ copy on older branches has the previous rule). Rewritten here so that training and
# testing do not need Node. A finished match moves a seat's rating by K × (its result - an even result).
SITE_ELO_K = 16
EVEN_RESULT = 0.5
# The result each final place earns, 1st to 4th.
PLACE_RESULTS = (1.0, 0.5625, 0.25, 0.1875)

# What puts the Elo and win targets on the points scale (stage plan `specialist_arms`, step 3 spec, part 4).
# Each is how far apart the legal moves of one choice are in points, divided by how far apart they are in
# Elo or in win chance. Measured on saved play-outs by scripts/match_aware/mix_pricing.py.
ELO_TARGET_SCALE = 0.497
WIN_TARGET_SCALE = 5.63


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


def site_elo_change(final_scores, seat):
    """
    The rating points stackerbot.org gives one seat for a finished match, whatever the four ratings are.
    final_scores: tuple of NUM_SEATS ints. seat: the seat to rate.
    A 6-4-2-0 match gives about +6, +2, -2, -6. The four changes sum to 0.
    The site also ranks players who left a match below the rest; bots never leave, so that is not here.
    """
    own_score = final_scores[seat]

    # Half of the result is the final place. Tied seats share the average of the places they cover.
    seats_above = 0
    seats_tied = 0
    for score in final_scores:
        if score > own_score:
            seats_above = seats_above + 1
        elif score == own_score:
            seats_tied = seats_tied + 1
    place_result = sum(PLACE_RESULTS[seats_above:seats_above + seats_tied]) / seats_tied

    # The other half is points: this seat's share of the points it and one rival scored, averaged over rivals.
    share_total = 0.0
    for rival in range(NUM_SEATS):
        if rival == seat:
            continue
        pair_points = own_score + final_scores[rival]
        if pair_points > 0:
            share_total = share_total + own_score / pair_points
        else:
            share_total = share_total + EVEN_RESULT
    points_result = share_total / (NUM_SEATS - 1)

    result = (place_result + points_result) / 2
    return SITE_ELO_K * (result - EVEN_RESULT)


def match_elo_table(win_table, points_to_win=POINTS_TO_WIN, score_cap=SCORE_CAP):
    """
    The rating change each seat can expect from the whole match, at every score vector in win_table.
    win_table: match_win_table's output (its keys are every reachable vector).
    Returns a dict: score tuple -> tuple of NUM_SEATS expected rating changes (summing to 0).

    How: the same equal-skill model as match_win_table. A finished match is worth its rating change.
    Every hand adds 3 points in total, so walking the vectors from the highest total down sees all
    12 next vectors before the vector they follow, which is worth their average.
    """
    orders = finish_orders()
    elo_table = {}
    for scores in sorted(win_table, key=sum, reverse=True):
        finished = final_win_shares(scores, points_to_win, score_cap) is not None
        elo_changes = []
        for seat in range(NUM_SEATS):
            if finished:
                elo_changes.append(site_elo_change(scores, seat))
            else:
                total = 0.0
                for first_seat, second_seat in orders:
                    total = total + elo_table[scores_after_hand(scores, first_seat, second_seat)][seat]
                elo_changes.append(total / len(orders))
        elo_table[scores] = tuple(elo_changes)
    return elo_table


def match_targets(scores_before, hand_points, win_table, elo_table):
    """
    What one finished hand was worth to each seat, as the match-aware net's three training targets.
    scores_before: NUM_SEATS ints, the match scores the hand was played at.
    hand_points: NUM_SEATS numbers, the points the hand paid each seat (2, 1, 0 and 0).
    win_table, elo_table: match_win_table's and match_elo_table's outputs.
    Returns a list of NUM_SEATS tuples (points, Elo target, win target), the order of the net's outputs.
      A seat's Elo target is ELO_TARGET_SCALE x (its expected rating change after the hand - before it).
      Its win target is WIN_TARGET_SCALE x (its win chance after the hand - before it).

    The tables hold a finished match's real result, so the last hand of a match needs no special case.
    Scores no match can reach are not in the tables and raise KeyError.
    """
    before = tuple(scores_before)
    scores_after = []
    for seat in range(NUM_SEATS):
        scores_after.append(before[seat] + hand_points[seat])
    after = tuple(scores_after)

    targets = []
    for seat in range(NUM_SEATS):
        elo_gain = elo_table[after][seat] - elo_table[before][seat]
        win_gain = win_table[after][seat] - win_table[before][seat]
        targets.append((float(hand_points[seat]), ELO_TARGET_SCALE * elo_gain, WIN_TARGET_SCALE * win_gain))
    return targets
