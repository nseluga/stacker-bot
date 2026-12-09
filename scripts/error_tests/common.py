"""
Shared parts of the behavior tests T1-T5 (stage plan `specialist_analysis`, stage 4).

Holds the names, bins and small helpers every test uses, and the table-row builders: mean_row (a
rate or gap with a 95% deal-bootstrap CI) and difference_row (group A minus group B, both means
recomputed from the same resampled deals). Each row is one line of behavior_tests.csv.
"""

import numpy as np
from build_playout_values import FOUR_PLAYERS, HEURISTIC, SELF, STYLES

from stacker.decision_table import PASS_KIND
from stacker.game import PASS
from stacker.moves import cards_by_rank
from stacker.style_profiles import (draw_deals, number_grouped_rows, pattern_label, per_deal_counts, resampled_shares,
                                    share_with_bootstrap_ci, CI_HIGH_PERCENT, CI_LOW_PERCENT)

FIELDS = [SELF, HEURISTIC, STYLES]
# Seat agent names in the replay rows. The styles table's net seat is the 60M seed-20 net.
NET = "net"
HEURISTIC_AGENT = "heuristic"
GREEDY_AGENT = "greedy"
NET_60M = "net 60M"

# A rival at most this many cards from going out is "near" in the gap subsets (T2, T3).
NEAR_RIVAL_MAX = 2
# Own cards left: the subsets of T1, T3 and the bins T4 compares within.
OWN_BINS = [(1, 3, "own 1-3"), (4, 7, "own 4-7"), (8, 13, "own 8+")]
ALL_SPOTS = "all"
# One deck has 4 copies of a rank; holding all 4 is a bomb.
QUAD_SIZE = 4

# Row types: a rate (X of Y spots), a gap (points), a difference of two groups, a T5 shift.
RATE = "rate"
GAP = "gap"
DIFFERENCE = "difference"
SHIFT = "shift vs self"
# The columns of behavior_tests.csv.
TABLE_COLUMNS = ["test", "subset", "field", "type", "x", "y", "mean", "low", "high"]


def move_label(action):
    """An action's pattern label (pass, single, pair, ..., bomb), as decision-table rows name it."""
    if action == PASS:
        return pattern_label({"kind": PASS_KIND, "group_size": None, "num_ranks": None})
    else:
        return pattern_label({"kind": action.pattern.kind, "group_size": action.pattern.group_size,
                              "num_ranks": action.pattern.num_ranks})


def top_move_index(row, keep):
    """
    The index of the highest-Q move among the moves keep accepts, or None when it accepts none.
    row: a playout row (q_values, move_texts, move_patterns). keep: index -> True to consider it.
    Equal Q goes to the lowest index, as the net's own pick does (dmc.choose_action).
    """
    best_index = None
    for index in range(len(row["q_values"])):
        if not keep(index):
            continue
        if best_index is None or row["q_values"][index] > row["q_values"][best_index]:
            best_index = index
    return best_index


def bin_of(count, bins):
    """The label of the (low, high, label) bin holding count."""
    for low, high, label in bins:
        if low <= count <= high:
            return label
    raise ValueError(f"count {count} is outside every bin")


def nearest_rival_cards(row):
    """The fewest cards any other seat still holding cards has (cards_left_0 .. cards_left_3)."""
    fewest = None
    for seat in range(FOUR_PLAYERS):
        cards_left = row[f"cards_left_{seat}"]
        if seat == row["seat"] or cards_left == 0:
            continue
        if fewest is None or cards_left < fewest:
            fewest = cards_left
    return fewest


def quad_ranks(hand):
    """The ranks of which hand holds all QUAD_SIZE copies (a bomb, one deck)."""
    ranks = []
    for rank, rank_cards in cards_by_rank(hand).items():
        if len(rank_cards) == QUAD_SIZE:
            ranks.append(rank)
    return ranks


def mean_row(test, subset, field, kind, rows, value_of_row, rng):
    """
    One table row: the mean of value_of_row over rows with a 95% deal-bootstrap CI.
    kind: RATE (value 1 or 0; x counts the 1s) or GAP. Returns None when rows is empty.
    """
    if len(rows) == 0:
        return None

    def everything(row):
        return ALL_SPOTS

    n, mean, low, high = share_with_bootstrap_ci(rows, everything, value_of_row, rng)[ALL_SPOTS]
    x = None
    if kind == RATE:
        x = 0
        for row in rows:
            x += value_of_row(row)
    return {"test": test, "subset": subset, "field": field, "type": kind, "x": x, "y": n,
            "mean": float(mean), "low": low, "high": high}


def group_difference_with_bootstrap_ci(rows, group_of_row, value_of_row, group_a, group_b, rng):
    """
    Mean of group A minus mean of group B within one set of rows, with a 95% deal-bootstrap CI.
    rows: dicts with a deal field. group_of_row: row -> group or None. value_of_row: row -> number.
    Returns (n_a, n_b, difference, low, high), or None when a group has no rows.
    How: each draw picks deals with replacement and recomputes both means from the same deals, so a
    deal's luck moves both; the CI is the 2.5th and 97.5th percentiles of the draws' differences.
    """
    deal_number = {}
    group_number = {}
    grouped_rows = number_grouped_rows(rows, group_of_row, value_of_row, deal_number, group_number)
    if group_a not in group_number or group_b not in group_number:
        return None
    counting_rows, all_rows = per_deal_counts(grouped_rows, len(deal_number), len(group_number))
    draw_means = resampled_shares(draw_deals(len(deal_number), rng), counting_rows, all_rows)

    number_a = group_number[group_a]
    number_b = group_number[group_b]
    draw_differences = draw_means[:, number_a] - draw_means[:, number_b]
    low = float(np.nanpercentile(draw_differences, CI_LOW_PERCENT))
    high = float(np.nanpercentile(draw_differences, CI_HIGH_PERCENT))
    total_counting = counting_rows.sum(axis=0)
    total_all = all_rows.sum(axis=0)
    n_a = int(total_all[number_a])
    n_b = int(total_all[number_b])
    difference = total_counting[number_a] / n_a - total_counting[number_b] / n_b
    return n_a, n_b, float(difference), low, high


def difference_row(test, subset, field, rows, group_of_row, value_of_row, group_a, group_b, rng):
    """A DIFFERENCE table row from group_difference_with_bootstrap_ci; x and y hold the group sizes."""
    result = group_difference_with_bootstrap_ci(rows, group_of_row, value_of_row, group_a, group_b, rng)
    if result is None:
        return None
    n_a, n_b, difference, low, high = result
    return {"test": test, "subset": subset, "field": field, "type": DIFFERENCE, "x": n_a, "y": n_b,
            "mean": difference, "low": low, "high": high}


def keep_row(table_rows, row):
    """Appends row to table_rows unless it is None (a subset with no spots)."""
    if row is not None:
        table_rows.append(row)
