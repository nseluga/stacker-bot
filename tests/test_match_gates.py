"""
/ml-engineer verification gates for the match-aware arms (stage plan specialist_arms, step 3,
piece 14a). They must pass before an arm trains on teapot.

A match arm changes the net and its data together: each row's state also holds the four match
scores, the net gives three numbers for a move (points, Elo, win), and each row has three targets.
So every row here comes from a self-play hand of a match net, as in training.

Gates: shapes and the loss; the same moves memorized at two match scores with different targets;
the same seed gives the same losses over whole matches; the same rows get the same outputs twice.
One gate is covered by older tests, whose code the arms did not change: training deals never
overlap test deals (test_dmc.py). The gates that need the 300M net or minutes of training are in
scripts/match_gates.py.
"""

import random

import numpy as np
import pytest
import torch

from stacker.dmc import (
    NUM_PLAYERS,
    actor_loop,
    build_optimizer,
    collate_samples,
    hand_stream_name,
    learner_step,
    self_play_hand,
    unpack_hand,
)
from stacker.encode import ACTION_DIM, HISTORY_WINDOW, MATCH_SCORES_DIM, MOVE_DIM, STATE_DIM
from stacker.game import new_hand
from stacker.match_model import START_SCORES
from stacker.net import HEAD_MATCH, MATCH_OUTPUTS, OUTPUT_WIN, QNet, load_plain_weights

# Dev seed for the hands and the net (rule 2: seeds >= 10 outside confirm runs).
DEV_SEED = 10
ACTOR = 0
# Many exploring moves, not 1%, so a move drawn from an unseeded source would show.
EPSILON = 0.3
LEARNING_RATE = 1e-3
LOSS_TOLERANCE = 1e-5
# Arm E's blend, a third each, so that a move is picked by all three outputs.
EVEN_BLEND = (1 / 3, 1 / 3, 1 / 3)
# The weight test's other setting. At 1 a weight that never reached the loss would not show.
WIN_LOSS_WEIGHT = 0.7
# Scores late in a match, all different, where one hand moves the win chance a lot.
LATE_SCORES = (5, 1, 4, 2)

# The memory gate: 4 moves at two match scores each, 8 rows as in the other nets' gates.
MOVES_MEMORIZED = 4
OVERFIT_STEPS = 200
TARGET_TOLERANCE = 0.25
# The same-seed gate: enough hands to finish a match and start the next one.
DETERMINISM_HANDS = 12


def seeded_match_net():
    """A match net with the same random starting weights on every call."""
    torch.manual_seed(DEV_SEED)
    return QNet(head=HEAD_MATCH, match_blend=EVEN_BLEND)


def match_hand(net, match_scores):
    """
    Plays one dev hand at the given match scores: the same deal and random numbers on every call.
    net: the match net in every seat. match_scores: four ints, one per seat.
    Returns the hand's samples in self_play_hand's form, one per move.
    """
    hand_rng = random.Random(hand_stream_name(DEV_SEED, ACTOR, 0))
    state = new_hand(NUM_PLAYERS, hand_rng)
    state.match_scores = list(match_scores)
    samples, _ = self_play_hand(state, net, EPSILON, hand_rng)
    return samples


def outputs_for_one_row(net, sample):
    """
    The net's points, Elo and win outputs for one training row, a list of three floats. Builds the
    net's inputs from the row by hand, not through collate_samples, so a mistake there cannot hide.
    """
    state_vector, history, history_mask, action, _ = sample
    # [None] adds the batch axis: one row, with one action.
    with torch.no_grad():
        outputs = net.head_outputs(
            torch.from_numpy(state_vector)[None],
            torch.from_numpy(history)[None],
            torch.from_numpy(history_mask)[None],
            torch.from_numpy(action)[None],
        )
    return outputs[0, 0].tolist()


def test_a_match_batch_has_the_right_shapes_and_loss():
    # catches: numbers silently paired with the wrong row or output (a [B, 3] table read as if it
    # were [3, B] or [B, 1]); a win weight that never reaches the loss.
    net = seeded_match_net()
    batch = match_hand(net, LATE_SCORES)
    for state_vector, history, history_mask, action, targets in batch:
        assert state_vector.shape == (STATE_DIM + MATCH_SCORES_DIM,)
        assert history.shape == (HISTORY_WINDOW, MOVE_DIM)
        assert history_mask.shape == (HISTORY_WINDOW,)
        assert action.shape == (1, ACTION_DIM)
        assert len(targets) == MATCH_OUTPUTS

    net_inputs, _, returns = collate_samples(batch)
    state, history, history_mask, actions, _ = net_inputs
    outputs = net.head_outputs(state, history, history_mask, actions)
    assert outputs.shape == (len(batch), 1, MATCH_OUTPUTS)
    assert net(*net_inputs).shape == (len(batch), 1)
    assert returns.shape == (len(batch), MATCH_OUTPUTS)

    # The loss worked out one number at a time: every row counts the same, and within a row only
    # the win error is weighted.
    error_sum = 0.0
    for sample in batch:
        row_outputs = outputs_for_one_row(net, sample)
        for output_index in range(MATCH_OUTPUTS):
            squared_error = (row_outputs[output_index] - sample[4][output_index]) ** 2
            if output_index == OUTPUT_WIN:
                squared_error = WIN_LOSS_WEIGHT * squared_error
            error_sum += squared_error
    expected_loss = error_sum / len(batch)

    optimizer = build_optimizer(net, "adam", LEARNING_RATE)
    loss, _ = learner_step(net, optimizer, batch, win_loss_weight=WIN_LOSS_WEIGHT)
    assert loss == pytest.approx(expected_loss, abs=LOSS_TOLERANCE)


def test_net_memorizes_the_same_moves_at_two_match_scores():
    # catches: score inputs that never learn. They start at weight zero, as in the arms, and only
    # they tell the two copies of a move apart, so a net that cannot use them answers both alike.
    torch.manual_seed(DEV_SEED)
    plain_net = QNet()
    net = QNet(head=HEAD_MATCH, match_blend=EVEN_BLEND)
    load_plain_weights(net, plain_net)

    # At weight zero the scores change no move, so both hands are the same moves and cards.
    first_hand = match_hand(net, START_SCORES)[:MOVES_MEMORIZED]
    late_hand = match_hand(net, LATE_SCORES)[:MOVES_MEMORIZED]
    largest_gap = 0.0
    for first_row, late_row in zip(first_hand, late_hand, strict=True):
        assert np.array_equal(first_row[0][:STATE_DIM], late_row[0][:STATE_DIM])
        assert np.array_equal(first_row[3], late_row[3])
        largest_gap = max(largest_gap, abs(first_row[4][OUTPUT_WIN] - late_row[4][OUTPUT_WIN]))
    # One answer for both copies must miss one of them by more than the tolerance.
    assert largest_gap > 2 * TARGET_TOLERANCE

    batch = first_hand + late_hand
    optimizer = build_optimizer(net, "adam", LEARNING_RATE)
    for _ in range(OVERFIT_STEPS):
        learner_step(net, optimizer, batch)
    for sample in batch:
        assert outputs_for_one_row(net, sample) == pytest.approx(sample[4], abs=TARGET_TOLERANCE)


class HandsDone(Exception):
    """Raised by TrainingQueue to end an actor_loop call, which never returns by itself."""


class TrainingQueue:
    """
    Stands in for the actors' sample queue: each hand put on it trains the net at once, so the next
    hand is played by the updated net. losses holds one loss per hand, and first_states the state
    vector of each hand's first move. Raises HandsDone after DETERMINISM_HANDS hands.
    """

    def __init__(self, net):
        self.net = net
        self.optimizer = build_optimizer(net, "adam", LEARNING_RATE)
        self.losses = []
        self.first_states = []

    def put(self, item):
        _, _, _, packed_hand, _ = item
        samples = unpack_hand(packed_hand)
        loss, _ = learner_step(self.net, self.optimizer, samples)
        self.losses.append(loss)
        self.first_states.append(samples[0][0])
        if len(self.losses) == DETERMINISM_HANDS:
            raise HandsDone


def whole_match_training():
    """Trains a fresh match net through actor_loop. Returns the TrainingQueue that watched it."""
    net = seeded_match_net()
    queue = TrainingQueue(net)
    # actor_loop sets torch to one thread; the setting is put back for the tests that follow.
    threads_before = torch.get_num_threads()
    try:
        with pytest.raises(HandsDone):
            actor_loop(ACTOR, DEV_SEED, net, queue, EPSILON, HISTORY_WINDOW)
    finally:
        torch.set_num_threads(threads_before)
    return queue


def test_same_seed_gives_the_same_losses_over_whole_matches():
    # catches: a move or deal drawn from an unseeded source; match scores left over from one run
    # when the next one starts.
    first_run = whole_match_training()
    second_run = whole_match_training()
    assert first_run.losses == second_run.losses

    # The run must hold a match that ends and another that starts, or leftover scores could not
    # show. A hand at 0-0-0-0 has the same score cells as the run's first hand.
    start_cells = first_run.first_states[0][STATE_DIM:]
    matches_started = 0
    for first_state in first_run.first_states:
        if np.array_equal(first_state[STATE_DIM:], start_cells):
            matches_started += 1
    assert 1 < matches_started < DETERMINISM_HANDS


def test_playing_a_hand_does_not_change_the_net():
    # catches: a net that changes itself while it plays, so a tested net would give other answers
    # on its second hand than on its first.
    net = seeded_match_net()
    net_inputs, _, _ = collate_samples(match_hand(net, LATE_SCORES))
    with torch.no_grad():
        q_before = net(*net_inputs)
        match_hand(net, START_SCORES)
        q_after = net(*net_inputs)
    assert torch.equal(q_before, q_after)
