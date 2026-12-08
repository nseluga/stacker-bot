"""Tests for stacker.style_profiles (stage plan `specialist_analysis`, stage 2)."""

import numpy as np
import pytest

from stacker.style_profiles import (
    card_departures,
    plays_rank_in,
    pattern_label,
    phase_cells,
    ranks_played,
    share_difference_with_bootstrap_ci,
    share_with_bootstrap_ci,
)


def shape(kind, group_size, num_ranks):
    """A minimal decision-table row holding only the pattern fields."""
    return {"kind": kind, "group_size": group_size, "num_ranks": num_ranks}


# catches: a multi-run labelled run, a triple labelled pair, a bomb labelled set.
def test_every_shape_in_the_tables_gets_its_label():
    expected_labels = [
        (shape("pass", None, None), "pass"),
        (shape("set", 1, 1), "single"),
        (shape("set", 2, 1), "pair"),
        (shape("set", 3, 1), "triple"),
        (shape("run", 1, 5), "run"),
        (shape("run", 2, 3), "multi-run"),
        (shape("run", 3, 3), "multi-run"),
        (shape("bomb", 4, 1), "bomb"),
    ]
    for row, label in expected_labels:
        assert pattern_label(row) == label, row


# catches: an odd shape silently counted as a single or a pair.
def test_unknown_shape_raises():
    with pytest.raises(ValueError):
        pattern_label(shape("set", 4, 1))


def position(seat, cards_left_by_seat):
    """A minimal decision-table row holding only the phase fields."""
    row = {"deal": 0, "turn_index": 0, "seat": seat, "own_cards_left": cards_left_by_seat[seat]}
    for each_seat in range(len(cards_left_by_seat)):
        row[f"cards_left_{each_seat}"] = cards_left_by_seat[each_seat]
    return row


# catches: an off-by-one at a bin edge.
def test_bin_edges():
    expected_cells = [
        (position(0, [9, 13, 13, 13]), ("9-13", "9-13")),
        (position(0, [8, 8, 13, 13]), ("4-8", "4-8")),
        (position(0, [4, 4, 13, 13]), ("4-8", "4-8")),
        (position(0, [3, 3, 13, 13]), ("1-3", "2-3")),
        (position(0, [2, 2, 13, 13]), ("1-3", "2-3")),
        (position(0, [1, 1, 13, 13]), ("1-3", "1")),
    ]
    for row, cells in expected_cells:
        assert phase_cells(row) == cells, row


# catches: the acting seat counted in the opponent minimum.
def test_acting_seat_is_not_its_own_opponent():
    assert phase_cells(position(2, [7, 9, 2, 11])) == ("1-3", "4-8")


# catches: a finished seat counted as the biggest danger.
def test_finished_seats_are_skipped():
    assert phase_cells(position(0, [10, 0, 6, 12])) == ("9-13", "4-8")


# catches: "10" read by its first character; the suit symbol kept as part of the rank.
def test_ranks_of_written_cards():
    assert ranks_played("10♥ 10♠") == [7, 7]
    assert ranks_played("2♣ 3♠") == [12, 0]


# catches: a pass counted as a card in N2's totals.
def test_pass_plays_no_ranks():
    assert ranks_played("pass") == []


def counted_rows(deal, counting, not_counting):
    """Rows of one deal in one group: counting rows have counts True, the rest False."""
    rows = []
    for _ in range(counting):
        rows.append({"deal": deal, "counts": True})
    for _ in range(not_counting):
        rows.append({"deal": deal, "counts": False})
    return rows


def one_group(row):
    """Every row in the same group."""
    return "all"


def row_counts(row):
    """The test rows say whether they count."""
    return row["counts"]


# catches: averaging per-deal shares (0.5 here), which weights a short deal like a long one.
def test_share_is_ratio_of_sums():
    rows = counted_rows(0, 1, 0) + counted_rows(1, 0, 3)
    n, share, _low, _high = share_with_bootstrap_ci(rows, one_group, row_counts, np.random.default_rng(0))["all"]
    assert n == 4
    assert share == 0.25


# catches: resampling rows instead of deals (CI about [0.43, 0.57] here), too narrow for linked rows.
def test_ci_resamples_whole_deals():
    rows = counted_rows(0, 100, 0) + counted_rows(1, 0, 100)
    _n, _share, low, high = share_with_bootstrap_ci(rows, one_group, row_counts, np.random.default_rng(0))["all"]
    assert low == 0
    assert high == 1


# catches: A's and B's deals drawn independently (a wide CI around 0 would grey out real gaps).
def test_difference_draws_the_same_deals_for_both_sides():
    rows = counted_rows(0, 3, 1) + counted_rows(1, 0, 4) + counted_rows(2, 2, 2)
    _n_a, _n_b, difference, low, high = share_difference_with_bootstrap_ci(
        rows, rows, one_group, row_counts, np.random.default_rng(0))["all"]
    assert (difference, low, high) == (0, 0, 0)


# catches: the sign flipped (B minus A), which paints the map's colours the wrong way round.
def test_difference_is_a_minus_b():
    rows_a = counted_rows(0, 2, 0) + counted_rows(1, 2, 0)
    rows_b = counted_rows(0, 0, 2) + counted_rows(1, 0, 2)
    _n_a, _n_b, difference, _low, _high = share_difference_with_bootstrap_ci(
        rows_a, rows_b, one_group, row_counts, np.random.default_rng(0))["all"]
    assert difference == 1


# catches: a pair counted as one card (each card of the play must give a record).
def test_a_pair_departs_as_two_cards():
    row = {"deal": 3, "own_cards_left": 9, "action": "10♥ 10♠"}
    records = card_departures([row])
    assert records == [{"deal": 3, "rank": 7, "own_cards_left": 9},
                       {"deal": 3, "rank": 7, "own_cards_left": 9}]


def cards_left(row):
    """The test rows carry the number to average."""
    return row["cards_left"]


# catches: averaging per-deal means (4 here) instead of the ratio of sums over deals (15 / 3 = 5).
def test_numeric_counts_give_a_mean():
    rows = [{"deal": 0, "cards_left": 10}, {"deal": 0, "cards_left": 4}, {"deal": 1, "cards_left": 1}]
    n, mean, _low, _high = share_with_bootstrap_ci(rows, one_group, cards_left, np.random.default_rng(0))["all"]
    assert (n, mean) == (3, 5)


# catches: a band edge off by one rank, or only the first card written checked.
def test_rank_band_includes_both_edges_and_every_card():
    assert plays_rank_in("10", "J", {"action": "3♦ J♠"})
    assert plays_rank_in("A", "2", {"action": "2♣"})
    assert not plays_rank_in("Q", "K", {"action": "J♠"})
    assert not plays_rank_in("Q", "K", {"action": "A♠"})
