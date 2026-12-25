"""
/ml-engineer verification gates for the ExIt arm (stage plan specialist_arms, step 2, piece 6a).
They must pass before the arm trains on teapot.

ExIt changes only the training rows: at some close late choices the net's other top moves are
played to the end too, and each adds an extra row, the same view with the other move and the score
it led to. So every batch here comes from a self-play hand with ExIt on and holds both kinds of row.

Gates: shapes and the averaged loss; eight rows memorized, with one choice in them under two moves;
the same seed gives the same losses.
Two gates are covered by older tests, whose code ExIt did not change: training deals never overlap
test deals (test_dmc.py), and scoring the same data twice is identical (test_net.py). The gates
that need the 300M net or minutes of training are in scripts/exit_gates.py.
"""

import random

import numpy as np
import pytest
import torch

from stacker.dmc import (
    NUM_PLAYERS,
    build_optimizer,
    collate_samples,
    hand_stream_name,
    learner_step,
    self_play_hand,
)
from stacker.encode import ACTION_DIM, HISTORY_WINDOW, MOVE_DIM, STATE_DIM
from stacker.game import new_hand
from stacker.net import QNet

# Dev seed for the hands and the net (rule 2: seeds >= 10 outside confirm runs).
DEV_SEED = 10
ACTOR = 0
# Half of the close late choices are played out, not 11%, so one hand holds extra rows for sure.
PLAY_OUT_CHANCE = 0.5
# Many exploring moves, not 1%, so a play-out with unseeded luck would show.
EPSILON = 0.3
LEARNING_RATE = 1e-3
LOSS_TOLERANCE = 1e-5
# The memory gate: 8 rows, as in the control net's gates (tests/test_net.py).
BATCH_SIZE = 8
OVERFIT_STEPS = 200
# Scores are whole numbers (0, 1 or 2), so a Q this near its score is nearest to that one.
SCORE_TOLERANCE = 0.25
# The same-seed gate: hands played, with one update after each.
DETERMINISM_HANDS = 3


def seeded_net():
    """A QNet with the same random starting weights on every call."""
    torch.manual_seed(DEV_SEED)
    return QNet()


def exit_hand(net, hand_index):
    """
    Plays one dev hand with ExIt on, from the random streams actor_loop would give it.
    net: the QNet in every seat. hand_index: int, which hand of the actor's stream.
    Returns (played_rows, extra_rows), two lists of samples in self_play_hand's form.
    """
    stream_name = hand_stream_name(DEV_SEED, ACTOR, hand_index)
    hand_rng = random.Random(stream_name)
    samples, trace = self_play_hand(
        new_hand(NUM_PLAYERS, hand_rng),
        net,
        EPSILON,
        hand_rng,
        exit_rng=random.Random(stream_name + ":exit"),
    )
    # The rows of the moves really played come first, one per move of the trace.
    return samples[: len(trace)], samples[len(trace) :]


def score_one_row(net, sample):
    """
    The net's Q for one training row, a float. Builds the net's inputs from the row by hand, not
    through collate_samples, so a mistake there cannot hide itself.
    """
    state_vector, history, history_mask, action, _ = sample
    # [None] adds the batch axis: one row, with one action.
    with torch.no_grad():
        q_values = net(
            torch.from_numpy(state_vector)[None],
            torch.from_numpy(history)[None],
            torch.from_numpy(history_mask)[None],
            torch.from_numpy(action)[None],
            torch.ones(1, 1, dtype=torch.bool),
        )
    return q_values.item()


def played_row_of(extra_row, played_rows):
    """The row of the move really played at the choice extra_row was tried at: the same view."""
    for played_row in played_rows:
        same_state = np.array_equal(played_row[0], extra_row[0])
        same_history = np.array_equal(played_row[1], extra_row[1])
        if same_state and same_history:
            return played_row
    raise AssertionError("an extra row's view matches no move of the hand")


def test_a_batch_with_extra_rows_has_the_right_shapes_and_loss(monkeypatch):
    # catches: an extra row built with other shapes than a played one; a loss that broadcasts
    # [B, 1] against [B], or gives the extra rows another weight.
    monkeypatch.setattr("stacker.dmc.EXIT_PLAY_OUT_CHANCE", PLAY_OUT_CHANCE)
    net = seeded_net()
    played_rows, extra_rows = exit_hand(net, 0)
    assert len(extra_rows) > 0

    for state_vector, history, history_mask, action, score in played_rows + extra_rows:
        assert state_vector.shape == (STATE_DIM,)
        assert history.shape == (HISTORY_WINDOW, MOVE_DIM)
        assert history_mask.shape == (HISTORY_WINDOW,)
        assert action.shape == (1, ACTION_DIM)
        assert isinstance(score, float)

    batch = played_rows + extra_rows
    net_inputs, _, returns = collate_samples(batch)
    assert net(*net_inputs).shape == (len(batch), 1)
    assert returns.shape == (len(batch),)

    # The loss worked out row by row: every row's squared error counts the same.
    squared_errors = []
    for sample in batch:
        squared_errors.append((score_one_row(net, sample) - sample[4]) ** 2)
    expected_loss = sum(squared_errors) / len(squared_errors)
    loss, _ = learner_step(net, build_optimizer(net, "adam", LEARNING_RATE), batch)
    assert loss == pytest.approx(expected_loss, abs=LOSS_TOLERANCE)


def test_net_memorizes_one_choice_under_two_moves(monkeypatch):
    # catches: an extra row that carries the played move instead of the tried one (two scores for
    # one input cannot both be learned); a batch that pairs a row with another row's score.
    monkeypatch.setattr("stacker.dmc.EXIT_PLAY_OUT_CHANCE", PLAY_OUT_CHANCE)
    net = seeded_net()
    played_rows, extra_rows = exit_hand(net, 0)

    # One choice where the tried move and the played move ended in different scores.
    batch = []
    for extra_row in extra_rows:
        played_row = played_row_of(extra_row, played_rows)
        if len(batch) == 0 and played_row[4] != extra_row[4]:
            batch = [extra_row, played_row]
    assert len(batch) == 2

    # The rest of the batch is the hand's first moves.
    for sample in played_rows[: BATCH_SIZE - len(batch)]:
        batch.append(sample)

    optimizer = build_optimizer(net, "adam", LEARNING_RATE)
    for _ in range(OVERFIT_STEPS):
        learner_step(net, optimizer, batch)
    for sample in batch:
        assert score_one_row(net, sample) == pytest.approx(sample[4], abs=SCORE_TOLERANCE)


def exit_training_losses():
    """
    Trains a fresh net on DETERMINISM_HANDS hands with ExIt on, one update per hand, each hand
    played by the net the last update left.
    Returns (losses, num_extra_rows): the loss of each update, and the extra rows trained on.
    """
    net = seeded_net()
    optimizer = build_optimizer(net, "adam", LEARNING_RATE)
    losses = []
    num_extra_rows = 0
    for hand_index in range(DETERMINISM_HANDS):
        played_rows, extra_rows = exit_hand(net, hand_index)
        loss, _ = learner_step(net, optimizer, played_rows + extra_rows)
        losses.append(loss)
        num_extra_rows += len(extra_rows)
    return losses, num_extra_rows


def test_same_seed_gives_the_same_losses(monkeypatch):
    # catches: play-outs that draw from an unseeded random source, so a run could not be repeated.
    monkeypatch.setattr("stacker.dmc.EXIT_PLAY_OUT_CHANCE", PLAY_OUT_CHANCE)
    first_losses, num_extra_rows = exit_training_losses()
    second_losses, _ = exit_training_losses()
    assert num_extra_rows > 0
    assert first_losses == second_losses
