"""Tests for src/stacker/oracle.py and the oracle path through encode_decision, dmc and the loader, the oracle-input block (stage plan `specialist_levers`, stage 2c)."""

import hashlib
import random

import numpy as np
import torch

from stacker.encode import CARD_GRID_SHAPE, CARD_GRID_SIZE, STATE_DIM, card_grid, encode_decision
from stacker.game import apply_action, legal_actions, new_hand, observe
from stacker.dmc import load_checkpoint_net, self_play_hand
from stacker.net import QNet
from stacker.oracle import ORACLE_DIM, ORACLE_OWNERS, oracle_owner_block

# 4p1d is the dev net's config; 5 players adds a second deck config to the check.
PLAYER_COUNTS = (4, 5)
# Moves played before building the block, so cards are played and hand sizes differ.
MOVES_BEFORE_BLOCK = 12
TEST_SEED = 22
ALL_RANKS = tuple(range(CARD_GRID_SHAPE[2]))
# The oracle-2s arm: rank 12 is the 2, the top rank.
TWOS = (12,)


def mid_hand_states():
    """Yields (state, seat to act) a few moves into a real hand, for each player count."""
    rng = random.Random(TEST_SEED)
    for num_players in PLAYER_COUNTS:
        state = new_hand(num_players, rng)
        for move_index in range(MOVES_BEFORE_BLOCK):
            apply_action(state, legal_actions(state)[0])
        yield state, state.turn


# catches: a wrong seat rotation (column o not the seat o + 1 after the actor), own or played
# cards leaking into the block, the aside in the wrong column, and stray 1s in unused columns.
def test_all_ranks_block_columns_are_the_real_hands():
    for state, seat in mid_hand_states():
        num_players = len(state.hands)
        block = oracle_owner_block(state, seat, ALL_RANKS)
        assert block.shape == (CARD_GRID_SIZE, ORACLE_OWNERS)

        # Column o is exactly the hand of the seat o + 1 places after the actor.
        for owner in range(num_players - 1):
            rival = (seat + owner + 1) % num_players
            assert np.array_equal(block[:, owner], card_grid(state.hands[rival]).reshape(-1))
        assert np.array_equal(block[:, num_players - 1], card_grid(state.aside).reshape(-1))
        assert not block[:, num_players:].any()


# catches: the rank group ignored or applied on the wrong grid axis (a card outside R shown,
# or a card inside R dropped).
def test_rank_group_keeps_exactly_its_ranks():
    for state, seat in mid_hand_states():
        full_block = oracle_owner_block(state, seat, ALL_RANKS).reshape(CARD_GRID_SHAPE + (ORACLE_OWNERS,))
        twos_block = oracle_owner_block(state, seat, TWOS).reshape(CARD_GRID_SHAPE + (ORACLE_OWNERS,))

        # Expected: the full block with every rank outside R zeroed.
        expected = np.zeros_like(full_block)
        expected[:, :, TWOS, :] = full_block[:, :, TWOS, :]
        assert np.array_equal(twos_block, expected)
        assert twos_block.any()


# catches: the oracle block in the wrong place or of the wrong width, a transposed flatten (owner
# columns first instead of card rows), and the state part changed by adding the block.
def test_encode_decision_appends_the_block_after_the_state():
    for state, seat in mid_hand_states():
        observation = observe(state, [])
        actions = legal_actions(state)
        block = oracle_owner_block(state, seat, ALL_RANKS)

        plain_state = encode_decision(observation, actions)[0]
        oracle_state = encode_decision(observation, actions, oracle_block=block)[0]

        assert oracle_state.shape == (STATE_DIM + CARD_GRID_SIZE * ORACLE_OWNERS,)
        assert np.array_equal(oracle_state[:STATE_DIM], plain_state)
        # Card c's owner columns sit at STATE_DIM + c * ORACLE_OWNERS onward.
        for card_cell in range(CARD_GRID_SIZE):
            start = STATE_DIM + card_cell * ORACLE_OWNERS
            assert np.array_equal(oracle_state[start:start + ORACLE_OWNERS], block[card_cell])


# Hash of the samples of GOLDEN_HANDS fixed-seed self-play hands, recorded at commit e698eca,
# before the oracle path existed. Random play (epsilon 1) keeps the hash free of the net's
# floating-point output, so it is the same on any machine.
GOLDEN_SAMPLES_SHA256 = "74363e757376d6bf81be375f2b69d94033f3229c53beb6161a7e0df8510a01da"
GOLDEN_HANDS = 3
GOLDEN_PLAYERS = 4
RANDOM_PLAY = 1.0
NET_SEED = 0


def self_play_samples(hand_index, net, oracle_ranks):
    """Samples and trace of one seeded self-play hand, and the name of its rng stream."""
    stream_name = f"golden:{hand_index}"
    rng = random.Random(stream_name)
    state = new_hand(GOLDEN_PLAYERS, rng)
    samples, trace = self_play_hand(state, net, RANDOM_PLAY, rng, oracle_ranks=oracle_ranks)
    return samples, trace, stream_name


# catches: any change to vanilla training samples from the oracle path (decision log
# 2026-12-10: byte-identical before and after), e.g. a block added with no oracle ranks.
def test_vanilla_self_play_samples_are_unchanged():
    torch.manual_seed(NET_SEED)
    net = QNet()
    digest = hashlib.sha256()
    for hand_index in range(GOLDEN_HANDS):
        samples, _, _ = self_play_samples(hand_index, net, ())
        for state_vector, history, history_mask, taken_action, hand_return in samples:
            for part in (state_vector, history, history_mask, taken_action):
                digest.update(part.tobytes())
            digest.update(repr(hand_return).encode())
    assert digest.hexdigest() == GOLDEN_SAMPLES_SHA256


# catches: the block built for the wrong seat, from a stale state (the deal instead of the
# position faced), or not added to the samples at all.
def test_oracle_samples_carry_the_live_block_of_the_deciding_seat():
    torch.manual_seed(NET_SEED)
    net = QNet(oracle_dim=ORACLE_DIM)
    samples, trace, stream_name = self_play_samples(0, net, ALL_RANKS)

    # Replay the hand from the same deal; with no fixed seats, sample n is trace[n]'s decision.
    state = new_hand(GOLDEN_PLAYERS, random.Random(stream_name))
    assert len(samples) == len(trace)
    for sample_index in range(len(trace)):
        seat, action = trace[sample_index]
        state_vector = samples[sample_index][0]
        assert state_vector.shape == (STATE_DIM + ORACLE_DIM,)
        expected_block = oracle_owner_block(state, seat, ALL_RANKS).reshape(-1)
        assert np.array_equal(state_vector[STATE_DIM:], expected_block)
        apply_action(state, action)


# catches: the loader ignoring a run's oracle_ranks, so an oracle checkpoint cannot be scored.
def test_oracle_checkpoint_loads_at_its_width(tmp_path):
    torch.manual_seed(NET_SEED)
    saved_net = QNet(oracle_dim=ORACLE_DIM)
    checkpoint_path = tmp_path / "checkpoint_000000.pt"
    torch.save(saved_net.state_dict(), checkpoint_path)

    loaded_net, _ = load_checkpoint_net(checkpoint_path, {"oracle_ranks": list(TWOS)})
    for name, tensor in saved_net.state_dict().items():
        assert torch.equal(loaded_net.state_dict()[name], tensor)
