"""Tests for scripts/owner_probe/collect.py (stage plan `specialist_levers`, stage 2b)."""

import random

import numpy as np
import torch
from owner_probe.collect import layer_activations

from stacker.decision_table import net_q_values
from stacker.game import apply_action, legal_actions, new_hand, observe
from stacker.net import QNet

FOUR_PLAYERS = 4
# A small untrained net: the check holds for any weights, and small keeps the test fast.
TEST_WIDTH = 32
TEST_HIDDEN_LAYERS = 3
TEST_HISTORY_WINDOW = 15
# Moves played first, so the history is not empty and the decision has several legal moves.
MOVES_BEFORE_DECISION = 6
TEST_SEED = 22
# Float tolerance: the same weights on a batch of one row instead of K rows.
TOLERANCE = 1e-5


# catches: tapping the wrong layer (a Linear's output before its ReLU, or a layer skipped),
# reading a different move's row, or joining the MLP input in a different order than the net.
# Passing the recorded last hidden layer through the net's own output layer must give exactly
# the Q the net reports for that move, for every move.
def test_last_hidden_layer_reproduces_the_nets_q():
    torch.manual_seed(TEST_SEED)
    net = QNet(width=TEST_WIDTH, hidden_layers=TEST_HIDDEN_LAYERS)
    net.eval()

    rng = random.Random(TEST_SEED)
    state = new_hand(FOUR_PLAYERS, rng)
    history = []
    for move_index in range(MOVES_BEFORE_DECISION):
        move = legal_actions(state)[0]
        history.append((state.turn, move))
        apply_action(state, move)
    observation = observe(state, history)
    actions = legal_actions(state)
    assert len(actions) >= 2

    q_values = net_q_values(net, TEST_HISTORY_WINDOW, observation, actions)
    output_layer = net.mlp[-1]
    for chosen_index in range(len(actions)):
        history_summary, hidden_layers = layer_activations(
            net, TEST_HISTORY_WINDOW, observation, actions, chosen_index)
        assert len(hidden_layers) == TEST_HIDDEN_LAYERS
        with torch.no_grad():
            q_from_hidden = output_layer(torch.from_numpy(hidden_layers[-1])).item()
        assert np.isclose(q_from_hidden, q_values[chosen_index], atol=TOLERANCE)
