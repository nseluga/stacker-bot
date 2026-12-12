"""Tests for scripts/owner_probe/keep_true_scale.py (stage plan `specialist_levers`, stage 2c follow-up)."""

import numpy as np
from owner_probe.fit import floor_card_scores
from owner_probe.keep_true_scale import calibration_table, keep_true_equivalent, keep_true_with_ci
from owner_probe.labels import NOT_UNSEEN

from stacker.encode import CARD_GRID_SIZE

# Hand-built rows: 3 rivals with unequal hand counts, so the chance hit rate is not 1/3.
CARDS_LEFT = np.array([[6, 3, 3], [10, 1, 1], [2, 2, 2]])
NUM_ROWS = 3
# Rows 0 and 1 come from one deal, row 2 from another: deals hold unequal card counts.
ROW_DEALS = np.array([5, 5, 9])
HALF_SURE_PROBABILITY = 0.6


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


def test_ci_resamples_pool_cards_like_the_point_estimate():
    # catches: per-deal sums that count seen cells (exp(0) = 1 each), or that average per-deal
    # means instead of pooling cards; either makes the all-deals resample miss the point value.
    # Also: the floor must read 0 in every resample, so its CI is exactly [0, 0].
    labels = build_labels()
    floor_losses, _ = floor_card_scores(CARDS_LEFT, labels)
    unseen = (labels != NOT_UNSEEN).astype(float)
    # A predictor that puts 0.6 on the true owner of every unseen card; seen cells stay at loss 0.
    predictor_losses = np.where(unseen > 0, -np.log(HALF_SURE_PROBABILITY), 0.0)

    # One resample that picks each of the 2 deals once is the full sample.
    all_deals_once = np.ones((1, 2), dtype=int)
    stats = keep_true_with_ci(predictor_losses, floor_losses, unseen, ROW_DEALS, all_deals_once)
    _, _, point = keep_true_equivalent(predictor_losses, floor_losses, unseen)
    assert np.isclose(stats["p_equivalent_low"], point)
    assert np.isclose(stats["p_equivalent_high"], point)

    # Uneven resamples: only the first deal, then only the second, then the second twice.
    uneven_resamples = np.array([[1, 0], [0, 1], [0, 2]])
    floor_stats = keep_true_with_ci(floor_losses, floor_losses, unseen, ROW_DEALS, uneven_resamples)
    assert abs(floor_stats["p_equivalent_low"]) < 1e-12
    assert abs(floor_stats["p_equivalent_high"]) < 1e-12


def test_floor_odds_read_exactly_calibrated():
    # catches: binning only the true owner's probability (every bin would read share_true 1), and
    # counting a rival with no cards left as a guess (the guess count would include its cells).
    # A 4th row adds a rival with no cards; the floor's n_j / N odds hold exactly in every row
    # (6 of 12 cards really are Left's), so each bin's stated mean equals its share true.
    cards_left = np.vstack([CARDS_LEFT, [[4, 4, 0]]])
    labels = np.full((NUM_ROWS + 1, CARD_GRID_SIZE), NOT_UNSEEN)
    labels[:NUM_ROWS] = build_labels()
    labels[NUM_ROWS, :4] = 0
    labels[NUM_ROWS, 4:8] = 1
    # Floor odds [T, C, O]: the same n_j / N on every card of a row.
    floor_odds = cards_left / cards_left.sum(axis=1, keepdims=True)
    probabilities = np.repeat(floor_odds[:, None, :], CARD_GRID_SIZE, axis=1)

    table = calibration_table(probabilities, labels, cards_left)
    total_guesses = 0
    for row in table:
        total_guesses = total_guesses + row["guesses"]
        if row["guesses"] > 0:
            assert np.isclose(row["mean_stated"], row["share_true"])
    # 30 unseen cards x 3 rivals, plus 8 cards x the 2 rivals who hold cards.
    assert total_guesses == 30 * 3 + 8 * 2
