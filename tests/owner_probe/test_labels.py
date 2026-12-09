"""Tests for scripts/owner_probe/labels.py (stage plan `specialist_levers`, stage 2b)."""

import random

import numpy as np
from owner_probe.labels import NOT_UNSEEN, owner_labels

from stacker.encode import STATE_UNSEEN, card_grid, encode_state, relative_slot
from stacker.game import apply_action, legal_actions, new_hand, observe

# 4p1d is the dev net's config; 5 players adds a second deck config to the check.
PLAYER_COUNTS = (4, 5)
# Moves played before labelling, so cards are on the history and hand sizes differ.
MOVES_BEFORE_LABELS = 12
TEST_SEED = 22


# catches: a wrong seat rotation (labels off by one slot or counted from the wrong seat), a seen
# card (own hand or played) leaking into the labels, an unseen card left unlabelled, and a layout
# that does not line up with the net's unseen block.
def test_labels_match_the_real_deal_and_the_unseen_block():
    rng = random.Random(TEST_SEED)
    for num_players in PLAYER_COUNTS:
        state = new_hand(num_players, rng)
        history = []
        for move_index in range(MOVES_BEFORE_LABELS):
            move = legal_actions(state)[0]
            history.append((state.turn, move))
            apply_action(state, move)
        seat = state.turn

        labels = owner_labels(state, seat)

        # Labelled cells are exactly the cells the net's state marks unseen.
        unseen_block = encode_state(observe(state, history))[STATE_UNSEEN]
        assert np.array_equal(labels != NOT_UNSEEN, unseen_block == 1.0)

        # Each rival's labelled cells are exactly that rival's real hand, and the aside's its own.
        for other_seat in range(num_players):
            if other_seat != seat:
                owner = relative_slot(other_seat, seat, num_players) - 1
                expected = card_grid(state.hands[other_seat]).reshape(-1) == 1.0
                assert np.array_equal(labels == owner, expected)
        aside_expected = card_grid(state.aside).reshape(-1) == 1.0
        assert np.array_equal(labels == num_players - 1, aside_expected)
