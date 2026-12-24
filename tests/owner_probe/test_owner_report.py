"""Tests for scripts/owner_probe/report.py (stage plan `specialist_levers`, stage 2b)."""

import math

import numpy as np
from owner_probe.labels import NOT_UNSEEN
from owner_probe.report import ACES_KINGS, EARLY, FLOOR, LATE, LOW_RANKS, TWOS, deal_bootstrap, slice_report

from stacker.encode import CARD_GRID_SIZE

# Two deals with very different card counts, so a mean of per-row means differs from the
# pooled mean: deal 0 has one row of 2 cards, deal 1 one row of 8 cards.
ROW_DEALS = np.array([0, 1])
FLOOR_SCORES = (np.array([2.0, 4.0]), np.array([1.0, 6.0]), np.array([2.0, 8.0]))
OTHER_SCORES = (np.array([1.0, 2.0]), np.array([2.0, 8.0]), np.array([2.0, 8.0]))
TWIN = "twin_of_floor"
OTHER = "other"


# catches: averaging per-row means instead of pooling cards (the pooled log-loss is 6/10 = 0.6;
# a mean of row means would give 0.75), unpaired resamples (a reading identical to the floor
# must have a gap CI of exactly [0, 0]), and a gap with the wrong sign.
def test_pooled_point_and_paired_gap():
    stats = deal_bootstrap({FLOOR: FLOOR_SCORES, TWIN: FLOOR_SCORES, OTHER: OTHER_SCORES}, ROW_DEALS)

    assert math.isclose(stats[FLOOR]["log_loss"], 6.0 / 10.0)
    assert math.isclose(stats[FLOOR]["accuracy"], 7.0 / 10.0)
    assert stats[TWIN]["gap_to_floor_low"] == 0.0
    assert stats[TWIN]["gap_to_floor_high"] == 0.0
    assert math.isclose(stats[OTHER]["gap_to_floor"], 3.0 / 10.0 - 6.0 / 10.0)


# Slices: two rows, each its own deal. Row 0 is late: its fewest rival in the hand holds 3. Row 1
# is early: its rivals still in hold 11 and 12; one rival who went out holds 0 and the aside 4,
# and neither may count. Grid cells by rank index % 13: 0 = a 3 (deck 0 spades), 11 = an A,
# 103 = the last cell, a deck-1 2.
SLICE_CARDS_LEFT = np.array([[3, 10, 12, 5], [0, 11, 12, 4]])
THREE_CELL = 0
ACE_CELL = 11
TWO_CELL = 103
SLICE_UNSEEN_CELLS = ((THREE_CELL, ACE_CELL, TWO_CELL), (THREE_CELL, TWO_CELL))
FLOOR_CARD_LOSS = 1.0
SHARP_TWO_LOSS = 0.5
SHARP = "sharp_on_twos"


# catches: a rank taken from the wrong grid axis (the 2 and the 3 would swap groups), a phase
# that counts out rivals or the aside (row 1 would turn late), a mask not applied before the
# row sums (every slice would carry the row's total), and slices that miss or double-count cards.
def test_slices_split_cards_by_phase_and_rank():
    labels = np.full((2, CARD_GRID_SIZE), NOT_UNSEEN)
    for row in range(2):
        for cell in SLICE_UNSEEN_CELLS[row]:
            labels[row, cell] = 0
    unseen = (labels != NOT_UNSEEN).astype(np.float64)
    floor_losses = unseen * FLOOR_CARD_LOSS
    # The sharp reading beats the floor on 2s only.
    sharp_losses = floor_losses.copy()
    sharp_losses[:, TWO_CELL] = SHARP_TWO_LOSS
    scores = {FLOOR: (floor_losses, unseen), SHARP: (sharp_losses, unseen)}

    slices = slice_report(scores, unseen, SLICE_CARDS_LEFT, np.array([0, 1]))

    found = {}
    for entry in slices:
        found[(entry["phase"], entry["rank_group"])] = entry
    expected_cards = {(LATE, TWOS): 1, (LATE, ACES_KINGS): 1, (LATE, LOW_RANKS): 1, (EARLY, TWOS): 1, (EARLY, LOW_RANKS): 1}
    assert set(found) == set(expected_cards)
    for key in expected_cards:
        assert found[key]["cards"] == expected_cards[key]
    assert math.isclose(found[(LATE, TWOS)]["stats"][SHARP]["gap_to_floor"], SHARP_TWO_LOSS - FLOOR_CARD_LOSS)
    assert found[(LATE, LOW_RANKS)]["stats"][SHARP]["gap_to_floor"] == 0.0
