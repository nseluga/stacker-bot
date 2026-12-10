"""Tests for scripts/owner_probe/fit.py (stage plan `specialist_levers`, stage 2b)."""

import math

import numpy as np
from owner_probe.fit import fit_owner_probe, floor_log_loss
from owner_probe.labels import NOT_UNSEEN

from stacker.encode import CARD_GRID_SIZE

# Synthetic probe data: SYNTHETIC_DEALS games of ROWS_PER_DEAL decisions, 3 rivals plus an
# empty aside, each rival holding between 1 and MAX_RIVAL_CARDS unseen cards.
SYNTHETIC_DEALS = 40
ROWS_PER_DEAL = 15
NUM_OWNERS = 4
NUM_RIVALS = 3
MAX_RIVAL_CARDS = 13
SYNTHETIC_SEED = 22
# Small batches and a larger step, so the few synthetic rows still get enough updates.
TEST_LEARNING_RATE = 1e-2
TEST_BATCH_SIZE = 64
# Shuffled control: the probe must land this close to the floor (mean log-loss per card).
CONTROL_TOLERANCE = 0.03
# Planted signal: the probe must get its mean log-loss per card below this.
PLANTED_MAX_LOSS = 0.1
# ... and its top guess right on at least this share of unseen cards (a few (card, owner)
# pairs never appear in the train rows, so their weight stays at 0).
PLANTED_MIN_ACCURACY = 0.99

# Owner card counts for the known answer: owner 0 holds half of the 12 unseen cards.
KNOWN_COUNTS = (6, 3, 3, 0)


# catches: a wrong normalizer (dividing by 13 or by the rivals only, not the unseen total), an
# owner index shifted against the labels, seen cells counted as cards, a wrong top guess.
# Known answer: owner 0 at 6/12 = 0.5, owners 1 and 2 at 3/12 = 0.25, so the loss sum is
# 6·ln 2 + 6·ln 4 = 18·ln 2 and the top guess (owner 0) is right on 6 of 12 cards.
def test_floor_matches_the_hand_computed_prior():
    labels = np.full((1, CARD_GRID_SIZE), NOT_UNSEEN, dtype=np.int64)
    card_index = 0
    for owner in range(len(KNOWN_COUNTS)):
        for card in range(KNOWN_COUNTS[owner]):
            labels[0, card_index] = owner
            card_index = card_index + 1
    cards_left = np.array([KNOWN_COUNTS], dtype=np.int64)

    loss_sums, correct_counts, card_counts = floor_log_loss(cards_left, labels)

    assert math.isclose(loss_sums[0], 18 * math.log(2))
    assert correct_counts[0] == 6
    assert card_counts[0] == 12


def synthetic_probe_data():
    """
    Random decision rows with a planted linear signal.
    Returns (features float32 [N, CARD_GRID_SIZE * NUM_OWNERS], labels int64 [N, CARD_GRID_SIZE],
    cards_left int64 [N, NUM_OWNERS], deals int64 [N]). features is the one-hot of (card, owner)
    for every unseen card, so a linear map can read each card's owner straight off it.
    """
    rng = np.random.default_rng(SYNTHETIC_SEED)
    num_rows = SYNTHETIC_DEALS * ROWS_PER_DEAL
    features = np.zeros((num_rows, CARD_GRID_SIZE * NUM_OWNERS), dtype=np.float32)
    labels = np.full((num_rows, CARD_GRID_SIZE), NOT_UNSEEN, dtype=np.int64)
    cards_left = np.zeros((num_rows, NUM_OWNERS), dtype=np.int64)
    deals = np.zeros(num_rows, dtype=np.int64)

    for row in range(num_rows):
        deals[row] = row // ROWS_PER_DEAL
        counts = rng.integers(1, MAX_RIVAL_CARDS + 1, size=NUM_RIVALS)
        cells = rng.permutation(CARD_GRID_SIZE)
        next_cell = 0
        for owner in range(NUM_RIVALS):
            cards_left[row, owner] = counts[owner]
            for card in range(counts[owner]):
                cell = cells[next_cell]
                labels[row, cell] = owner
                features[row, cell * NUM_OWNERS + owner] = 1.0
                next_cell = next_cell + 1
    return features, labels, cards_left, deals


def floor_mean_on(rows, cards_left, labels):
    """The floor's mean log-loss per unseen card over the given rows."""
    loss_sums, correct_counts, card_counts = floor_log_loss(cards_left[rows], labels[rows])
    return loss_sums.sum() / card_counts.sum()


# catches: train/test leakage (a held-out deal's rows in train, or standardizing with test rows),
# or a mask or prior offset that reads the answer. Labels and counts are moved to rows of other
# deals, so the features carry nothing about them; a probe that still beats the floor on
# held-out deals is getting the answer some other way.
def test_shuffled_labels_leave_the_probe_at_the_floor():
    features, labels, cards_left, deals = synthetic_probe_data()
    # Shift every row's answer by one deal, so each row is scored against another game's cards.
    shifted = (np.arange(len(deals)) + ROWS_PER_DEAL) % len(deals)
    result = fit_owner_probe(features, labels[shifted], cards_left[shifted], deals,
                             learning_rate=TEST_LEARNING_RATE, batch_size=TEST_BATCH_SIZE)
    probe_mean = result["loss_sums"].sum() / result["card_counts"].sum()
    floor_mean = floor_mean_on(result["test_rows"], cards_left[shifted], labels[shifted])
    assert abs(probe_mean - floor_mean) < CONTROL_TOLERANCE


# catches: a fitting, masking or softmax-axis bug that hides real signal (softmax over cards
# instead of owners, the mask dropping unseen cards, labels read against the wrong owner axis,
# weights never updated). The features carry each card's owner linearly, so the held-out loss
# must fall close to 0.
def test_planted_linear_signal_is_recovered():
    features, labels, cards_left, deals = synthetic_probe_data()
    result = fit_owner_probe(features, labels, cards_left, deals,
                             learning_rate=TEST_LEARNING_RATE, batch_size=TEST_BATCH_SIZE)
    probe_mean = result["loss_sums"].sum() / result["card_counts"].sum()
    assert probe_mean < PLANTED_MAX_LOSS
    assert result["correct_counts"].sum() / result["card_counts"].sum() > PLANTED_MIN_ACCURACY
