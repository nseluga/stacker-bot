"""
T2 blocking (stage plan `specialist_analysis`, stage 4).

Does the net pass less when a rival is close to going out (blocking it), compared with the
heuristic, the 60M net and site players? Rate: passes of open follows per nearest-rival bin.
Gap: where the net passed, its top-Q play's playout minus the pass's.
"""

from build_playout_values import FOUR_PLAYERS
from error_tests.common import FIELDS, GAP, NEAR_RIVAL_MAX, RATE, RATE_DIFFERENCE, bin_of, difference_row, keep_row, mean_row, nearest_rival_cards, top_move_index
from plot_style_profiles import SITE_ALL, SITE_WITHOUT_TOP

from stacker.game import PASS
from stacker.style_profiles import PASS_LABEL

# Groups in the T2 pass-rate rows that are not a replay agent.
SITE_GROUPS = [SITE_ALL, SITE_WITHOUT_TOP]
# The heuristic bot as a T2 player. Named apart from the heuristic field ("heuristic") so its rows
# can never be read as that field's.
HEURISTIC_GROUP = "heuristic agent"

# Nearest live rival's cards: the T2 rate bins. Near minus far is bin "1" minus bin "4-13".
RIVAL_BINS = [(1, 1, "1"), (2, 3, "2-3"), (4, 13, "4-13")]
NEAREST_BIN = "1"
FARTHEST_BIN = "4-13"


def is_open_follow(row):
    """A follow where the seat could play (more than one legal move, so a play besides pass)."""
    return not row["leading"] and not row["forced"]


def is_likely_second(row):
    """
    The seat holds the fewest cards of everyone apart from the nearest rival: if that rival goes
    out, this seat is the favorite for second place, so blocking it matters less than racing.
    """
    nearest = nearest_rival_cards(row)
    skipped_nearest = False
    for seat in range(FOUR_PLAYERS):
        cards_left = row[f"cards_left_{seat}"]
        if seat == row["seat"] or cards_left == 0:
            continue
        if cards_left == nearest and not skipped_nearest:
            skipped_nearest = True
            continue
        if cards_left < row["own_cards_left"]:
            return False
    return True


def blocking_rows(pass_groups, joined_by_field, rng):
    """
    T2 blocking.
    pass_groups: {group name: decision rows with leading, forced, action, seat, cards_left_*}, the
      players compared (the net per field, the heuristic, the 60M net, the site).
    Rate, per group and nearest-rival bin: passes of open follows; plus near minus far (bin "1"
      minus bin "4-13") with a deal-bootstrap CI.
    Gap, per field: on open follows where the net passed, its top-Q play's playout minus the pass's,
      per rival bin and on "likely second" spots with a near rival.
    Limits: the site is descriptive only (people play for the match, not the hand); scoring is
    2/1/0/0 per hand, so blocking a rival from first only helps if it lifts this seat to first.
    """
    table_rows = []
    for group, rows in pass_groups.items():
        follows = []
        for row in rows:
            if is_open_follow(row):
                follows.append(row)

        def passed(row):
            return int(row["action"] == PASS)

        for _low, _high, rival_label in RIVAL_BINS:
            bin_rows = []
            for row in follows:
                if bin_of(nearest_rival_cards(row), RIVAL_BINS) == rival_label:
                    bin_rows.append(row)
            keep_row(table_rows, mean_row("blocking", f"rival {rival_label}", group, RATE, bin_rows, passed, rng))

        def rival_bin(row):
            return bin_of(nearest_rival_cards(row), RIVAL_BINS)

        keep_row(table_rows, difference_row("blocking", "pass rate near - far", group, follows, rival_bin, passed,
                                            NEAREST_BIN, FARTHEST_BIN, rng, kind=RATE_DIFFERENCE))

    for field in FIELDS:
        passes = []
        for row in joined_by_field[field]:
            if is_open_follow(row) and row["action"] == PASS:
                passes.append(row)

        def play_gap(row):
            def is_play(index):
                return row["move_patterns"][index] != PASS_LABEL
            best_play = top_move_index(row, is_play)
            return row["playout_values"][best_play] - row["playout_values"][row["chosen_index"]]

        for _low, _high, rival_label in RIVAL_BINS:
            bin_rows = []
            for row in passes:
                if bin_of(nearest_rival_cards(row), RIVAL_BINS) == rival_label:
                    bin_rows.append(row)
            keep_row(table_rows, mean_row("blocking", f"rival {rival_label}", field, GAP, bin_rows, play_gap, rng))
        second_rows = []
        for row in passes:
            if nearest_rival_cards(row) <= NEAR_RIVAL_MAX and is_likely_second(row):
                second_rows.append(row)
        keep_row(table_rows, mean_row("blocking", "likely second, rival near", field, GAP, second_rows, play_gap, rng))
    return table_rows
