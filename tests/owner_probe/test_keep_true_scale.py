"""Tests for scripts/owner_probe/keep_true_scale.py (stage plan `specialist_levers`, stage 2c follow-up)."""

import numpy as np
from owner_probe.fit import floor_card_scores
from owner_probe.keep_true_scale import keep_true_equivalent
from owner_probe.labels import NOT_UNSEEN

from stacker.encode import CARD_GRID_SIZE

# Hand-built rows: 3 rivals with unequal hand counts, so the chance hit rate is not 1/3.
CARDS_LEFT = np.array([[6, 3, 3], [10, 1, 1], [2, 2, 2]])
NUM_ROWS = 3


def build_labels():
    """Owner labels [NUM_ROWS, CARD_GRID_SIZE] matching CARDS_LEFT; every other cell is NOT_UNSEEN."""
    labels = np.full((NUM_ROWS, CARD_GRID_SIZE), NOT_UNSEEN)
    for row in range(NUM_ROWS):
        cell = 0
        for owner in range(CARDS_LEFT.shape[1]):
            for _ in range(CARDS_LEFT[row, owner]):
                labels[row, cell] = owner
                cell = cell + 1
    return labels


def test_floor_reads_zero_and_perfect_reads_one():
    # catches: a wrong chance rate (1/3, or weighted by row instead of by card), and averaging
    # log-probabilities instead of probabilities (a perfect predictor would then not read 1).
    labels = build_labels()
    floor_losses, _ = floor_card_scores(CARDS_LEFT, labels)
    unseen = (labels != NOT_UNSEEN).astype(float)

    _, chance_hit_rate, floor_p = keep_true_equivalent(floor_losses, floor_losses, unseen)
    # By hand, card-weighted: each row adds sum_j n_j^2 / N over its N cards.
    # Row 1: 54 / 12 = 4.5; row 2: 102 / 12 = 8.5; row 3: 12 / 6 = 2. Total 15 over 30 cards = 0.5.
    # (1/3 would be wrong, and a per-row mean gives (0.375 + 0.708 + 0.333) / 3 = 0.472.)
    expected_rate = 0.5
    assert np.isclose(chance_hit_rate, expected_rate)
    assert abs(floor_p) < 1e-12

    perfect_losses = np.zeros(labels.shape)
    _, _, perfect_p = keep_true_equivalent(perfect_losses, floor_losses, unseen)
    assert np.isclose(perfect_p, 1.0)
