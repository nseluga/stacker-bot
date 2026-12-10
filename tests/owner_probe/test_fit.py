"""Tests for scripts/owner_probe/fit.py (stage plan `specialist_levers`, stage 2b)."""

import math

import numpy as np
import torch
from owner_probe.fit import build_mlp_probe, build_probe, fit_owner_probe, floor_log_loss, keep_train_share, split_deals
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
# ... and its top guess right on at least this share of unseen cards.
PLANTED_MIN_ACCURACY = 0.99

# The planted signal lives in NUM_RIVALS x NUM_RIVALS features (which rival holds which card
# block), so a probe of PLANTED_RANK, above that 9, can represent it exactly.
PLANTED_RANK = 16
BLOCK_SIZE = CARD_GRID_SIZE // NUM_RIVALS
# Low-rank shape check: a probe of rank SMALL_RANK on WIDE_FEATURES inputs.
WIDE_FEATURES = 64
SMALL_RANK = 4

# XOR planted signal: two active rivals split two card blocks, swapped when two feature bits
# differ. No linear map of the bits reads it; an MLP of XOR_WIDTH hidden units can.
XOR_RIVALS = 2
XOR_BLOCK_SIZE = CARD_GRID_SIZE // XOR_RIVALS
XOR_WIDTH = 16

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
    Random decision rows with a planted low-rank linear signal.
    The card grid is cut into NUM_RIVALS blocks of BLOCK_SIZE cells; each row deals every rival
    its cards from one block, the blocks assigned to rivals in a random order.
    Returns (features float32 [N, NUM_RIVALS * NUM_RIVALS], labels int64 [N, CARD_GRID_SIZE],
    cards_left int64 [N, NUM_OWNERS], deals int64 [N]). features is the one-hot of
    (block, rival) for each block, so a linear map of rank <= 9 reads every card's owner off it.
    """
    rng = np.random.default_rng(SYNTHETIC_SEED)
    num_rows = SYNTHETIC_DEALS * ROWS_PER_DEAL
    features = np.zeros((num_rows, NUM_RIVALS * NUM_RIVALS), dtype=np.float32)
    labels = np.full((num_rows, CARD_GRID_SIZE), NOT_UNSEEN, dtype=np.int64)
    cards_left = np.zeros((num_rows, NUM_OWNERS), dtype=np.int64)
    deals = np.zeros(num_rows, dtype=np.int64)

    for row in range(num_rows):
        deals[row] = row // ROWS_PER_DEAL
        counts = rng.integers(1, MAX_RIVAL_CARDS + 1, size=NUM_RIVALS)
        block_of_rival = rng.permutation(NUM_RIVALS)
        for owner in range(NUM_RIVALS):
            block = block_of_rival[owner]
            cards_left[row, owner] = counts[owner]
            features[row, block * NUM_RIVALS + owner] = 1.0
            # This rival's cards: a random subset of its block's cells.
            cells = block * BLOCK_SIZE + rng.permutation(BLOCK_SIZE)[:counts[owner]]
            for cell in cells:
                labels[row, cell] = owner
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
# weights never updated, both probe layers started at zero so neither gets a gradient). The
# features carry each card's owner through a rank-9 linear map, so at PLANTED_RANK the held-out
# loss must fall close to 0.
def test_planted_linear_signal_is_recovered():
    features, labels, cards_left, deals = synthetic_probe_data()
    result = fit_owner_probe(features, labels, cards_left, deals,
                             learning_rate=TEST_LEARNING_RATE, batch_size=TEST_BATCH_SIZE,
                             sizes=(PLANTED_RANK,))
    probe_mean = result["loss_sums"].sum() / result["card_counts"].sum()
    assert probe_mean < PLANTED_MAX_LOSS
    assert result["correct_counts"].sum() / result["card_counts"].sum() > PLANTED_MIN_ACCURACY


# catches: a probe that silently runs at full width (the rank limit is what stops it memorizing
# games), or one that does not start at the floor. The map from inputs to logits is L @ R, so
# its rank can be at most SMALL_RANK, and with L at zero every logit correction starts at 0.
def test_low_rank_probe_is_rank_limited_and_starts_at_the_floor():
    num_outputs = CARD_GRID_SIZE * NUM_OWNERS
    probe = build_probe(WIDE_FEATURES, num_outputs, SMALL_RANK)
    with torch.no_grad():
        corrections = probe(torch.randn(8, WIDE_FEATURES))
        # Give L random weights to read the map's rank; at its zero start the rank would be 0.
        torch.nn.init.normal_(probe[1].weight)
        full_map = probe[1].weight @ probe[0].weight
    assert bool((corrections == 0).all())
    assert full_map.shape == (num_outputs, WIDE_FEATURES)
    assert torch.linalg.matrix_rank(full_map) <= SMALL_RANK


def xor_probe_data():
    """
    Random decision rows whose owners follow the XOR of two feature bits.
    Two rivals hold cards (the third and the aside hold none); rival j's cards come from block j
    when the bits match and from the other block when they differ. Each block goes to each rival
    half the time and each bit alone says nothing, so only the pair of bits together tells.
    Returns (features float32 [N, 2], labels int64 [N, CARD_GRID_SIZE], cards_left int64
    [N, NUM_OWNERS], deals int64 [N]).
    """
    rng = np.random.default_rng(SYNTHETIC_SEED)
    num_rows = SYNTHETIC_DEALS * ROWS_PER_DEAL
    features = np.zeros((num_rows, 2), dtype=np.float32)
    labels = np.full((num_rows, CARD_GRID_SIZE), NOT_UNSEEN, dtype=np.int64)
    cards_left = np.zeros((num_rows, NUM_OWNERS), dtype=np.int64)
    deals = np.zeros(num_rows, dtype=np.int64)

    for row in range(num_rows):
        deals[row] = row // ROWS_PER_DEAL
        bits = rng.integers(0, 2, size=2)
        features[row] = bits
        counts = rng.integers(1, MAX_RIVAL_CARDS + 1, size=XOR_RIVALS)
        for owner in range(XOR_RIVALS):
            if bits[0] == bits[1]:
                block = owner
            else:
                block = 1 - owner
            cards_left[row, owner] = counts[owner]
            cells = block * XOR_BLOCK_SIZE + rng.permutation(XOR_BLOCK_SIZE)[:counts[owner]]
            for cell in cells:
                labels[row, cell] = owner
    return features, labels, cards_left, deals


# catches: an MLP probe that is secretly linear (ReLU missing, or the nonlinear flag ignored so
# the low-rank probe runs) or whose hidden layer never trains (started at zero, so no gradient).
# The owners follow an XOR of the two bits: the MLP must read it, and the linear probe on the
# same data must stay at the floor, which shows the data really needs the nonlinearity.
def test_mlp_probe_reads_a_signal_no_linear_probe_can():
    features, labels, cards_left, deals = xor_probe_data()

    mlp = fit_owner_probe(features, labels, cards_left, deals, learning_rate=TEST_LEARNING_RATE,
                          batch_size=TEST_BATCH_SIZE, nonlinear=True, sizes=(XOR_WIDTH,))
    mlp_mean = mlp["loss_sums"].sum() / mlp["card_counts"].sum()
    assert mlp_mean < PLANTED_MAX_LOSS

    linear = fit_owner_probe(features, labels, cards_left, deals, learning_rate=TEST_LEARNING_RATE,
                             batch_size=TEST_BATCH_SIZE)
    linear_mean = linear["loss_sums"].sum() / linear["card_counts"].sum()
    floor_mean = floor_mean_on(linear["test_rows"], cards_left, labels)
    assert abs(linear_mean - floor_mean) < CONTROL_TOLERANCE


# catches: an MLP probe whose output layer is not started at zero, so an untrained probe sits
# off the floor and every gap to the floor measures the random start, not what was learned.
def test_untrained_mlp_probe_is_the_floor():
    probe = build_mlp_probe(WIDE_FEATURES, CARD_GRID_SIZE * NUM_OWNERS, SMALL_RANK)
    with torch.no_grad():
        corrections = probe(torch.randn(8, WIDE_FEATURES))
    assert bool((corrections == 0).all())


# Learning curve shares: a quarter and a half of the training deals of the synthetic set.
QUARTER_SHARE = 0.25
HALF_SHARE = 0.5


# catches: a fresh shuffle per share (the half would not contain the quarter, so the curve would
# mix more data with different deals), keeping rows instead of whole deals, and a wrong count.
def test_train_shares_are_nested_whole_deals():
    deals = np.repeat(np.arange(SYNTHETIC_DEALS), ROWS_PER_DEAL)
    train_rows, unused_validation, unused_test = split_deals(deals)
    quarter = keep_train_share(train_rows, deals, QUARTER_SHARE)
    half = keep_train_share(train_rows, deals, HALF_SHARE)

    train_deals = np.unique(deals[train_rows])
    half_deals = np.unique(deals[half])
    assert len(half_deals) == round(HALF_SHARE * len(train_deals))
    assert np.isin(quarter, half).all()
    assert np.isin(half, train_rows).all()
    # Whole deals: every kept deal keeps all its rows.
    assert len(half) == len(half_deals) * ROWS_PER_DEAL
