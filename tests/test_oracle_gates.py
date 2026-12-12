"""
/ml-engineer verification gates for the oracle-input net (decision log 2026-12-10; stage plan
specialist_improve, step pa-s2c-gates). They must pass before any oracle arm trains on teapot.

The net is the oracle-all arm at the base width: QNet(oracle_dim=ORACLE_DIM), whose state input is
the 1,984 public state numbers followed by the 104 x 8 owner block (2,816), so the first MLP
layer reads history_hidden + 2,816 + ACTION_DIM = 3,073 numbers. The batch is the first 8
decisions of a real dev hand, each encoded with the live block of the seat to act.

Gates: shapes at every boundary; starting loss near mean(return^2); 8 decisions memorized; the
same seed gives the same losses; eval passes repeat exactly; the block's first-layer weights get
gradient and the block changes Q; and the batch's block decodes back to the real hands.
The label-shuffle check is skipped by decision (piece 5 plan): the block shows who holds cards,
never the return, so it cannot leak the target.
"""

import random

import numpy as np
import torch

from stacker.encode import ACTION_DIM, HISTORY_WINDOW, STATE_DIM, card_grid, encode_decision
from stacker.game import new_hand, play_out
from stacker.net import DEFAULT_HISTORY_HIDDEN, QNet, collate_decisions, q_loss
from stacker.oracle import ALL_RANKS, ORACLE_DIM, ORACLE_OWNERS, oracle_owner_block

# Dev seed for the hand and the net (rule 2: seeds >= 10 outside confirm runs).
DEV_SEED = 10
NUM_PLAYERS = 4
BATCH_SIZE = 8
# The same fixed returns and tolerances as the control net's gates (tests/test_net.py).
FIXED_RETURNS = (2.0, 1.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0)
INITIAL_LOSS_TOLERANCE = 0.1
DETERMINISM_STEPS = 5
OVERFIT_STEPS = 200
OVERFIT_LEARNING_RATE = 1e-3
OVERFIT_LOSS_CEILING = 1e-3
# The first MLP layer's input, oldest block first: history summary, state, oracle block, action.
ORACLE_START = DEFAULT_HISTORY_HIDDEN + STATE_DIM
ORACLE_END = ORACLE_START + ORACLE_DIM
MLP_INPUT_DIM = ORACLE_END + ACTION_DIM


def oracle_decisions():
    """
    Plays one dev hand with random legal actions, encoding each decision with the live oracle
    block of the seat to act (all ranks).
    Returns (decisions, rival_grids): decisions as encode_decision gives them, in play order;
    rival_grids[n] is float32 [104, NUM_PLAYERS - 1], the real hands of the rivals of decision n,
    next seat first, each as a flattened card grid, copied at the moment of the decision.
    """
    decisions = []
    rival_grids = []
    rng = random.Random(DEV_SEED)
    state = new_hand(NUM_PLAYERS, rng)

    def recording_agent(observation, actions, agent_rng):
        block = oracle_owner_block(state, observation.seat, ALL_RANKS)
        decisions.append(encode_decision(observation, actions, HISTORY_WINDOW, block))
        # Read straight from the hands, not through oracle_owner_block, to check it.
        grids = []
        for offset in range(1, NUM_PLAYERS):
            rival = (observation.seat + offset) % NUM_PLAYERS
            grids.append(card_grid(state.hands[rival]).reshape(-1))
        rival_grids.append(np.stack(grids, axis=1))
        return agent_rng.choice(actions)

    play_out(state, [recording_agent] * NUM_PLAYERS, rng)
    return decisions, rival_grids


def fixed_batch():
    """
    The first BATCH_SIZE oracle decisions, collated, as in test_net.fixed_batch.
    Returns (batch, taken_index, returns, rival_grids): batch is collate_decisions' 5-tuple;
    taken_index int64 [B], each decision's last real action; returns float32 [B];
    rival_grids the first BATCH_SIZE entries of oracle_decisions'.
    """
    decisions, rival_grids = oracle_decisions()
    batch = collate_decisions(decisions[:BATCH_SIZE])
    action_mask = batch[4]
    taken_index = action_mask.sum(dim=1) - 1
    returns = torch.tensor(FIXED_RETURNS)
    return batch, taken_index, returns, rival_grids[:BATCH_SIZE]


def seeded_oracle_net():
    """An oracle-width QNet (base width, depth and window) with weights fixed by DEV_SEED."""
    torch.manual_seed(DEV_SEED)
    return QNet(oracle_dim=ORACLE_DIM)


def training_losses(steps):
    """Trains a fresh seeded oracle net on the fixed batch; returns each step's loss before its update."""
    batch, taken_index, returns, _ = fixed_batch()
    net = seeded_oracle_net()
    optimizer = torch.optim.Adam(net.parameters(), lr=OVERFIT_LEARNING_RATE)
    losses = []
    for _ in range(steps):
        loss = q_loss(net(*batch), taken_index, returns)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


# catches: a block of the wrong width or a state built without it, which would only fail at the
# first layer, or a first layer still sized for the vanilla net.
def test_shapes_at_oracle_width():
    batch, _, _, _ = fixed_batch()
    state, history, history_mask, actions, action_mask = batch
    num_actions = actions.shape[1]
    assert state.shape == (BATCH_SIZE, STATE_DIM + ORACLE_DIM)
    assert actions.shape == (BATCH_SIZE, num_actions, ACTION_DIM)

    net = seeded_oracle_net()
    assert net.mlp[0].in_features == MLP_INPUT_DIM
    with torch.no_grad():
        assert net(*batch).shape == (BATCH_SIZE, num_actions)


# catches: the block's scale blowing up the first layer's output at the start.
def test_initial_loss_is_near_mean_squared_return():
    batch, taken_index, returns, _ = fixed_batch()
    with torch.no_grad():
        loss = q_loss(seeded_oracle_net()(*batch), taken_index, returns)
    assert abs(loss - (returns**2).mean()) < INITIAL_LOSS_TOLERANCE


# catches: the wider input breaking the path from input to loss.
def test_oracle_net_can_memorize_eight_decisions():
    assert training_losses(OVERFIT_STEPS)[-1] < OVERFIT_LOSS_CEILING


# catches: randomness in building the block or the wider net.
def test_same_seed_gives_identical_losses():
    assert training_losses(DETERMINISM_STEPS) == training_losses(DETERMINISM_STEPS)


# catches: an oracle forward pass that differs between two eval calls.
def test_eval_passes_are_bit_identical():
    batch, _, _, _ = fixed_batch()
    net = seeded_oracle_net()
    net.eval()
    with torch.no_grad():
        assert torch.equal(net(*batch), net(*batch))


# catches: a block that is all zeros or that the net never reads (no gradient, no effect on Q).
def test_the_block_reaches_the_net():
    batch, taken_index, returns, _ = fixed_batch()
    net = seeded_oracle_net()
    q_loss(net(*batch), taken_index, returns).backward()
    oracle_gradient = net.mlp[0].weight.grad[:, ORACLE_START:ORACLE_END]
    assert oracle_gradient.abs().sum() > 0

    # The same batch with the block zeroed must score differently.
    state, history, history_mask, actions, action_mask = batch
    blind_state = state.clone()
    blind_state[:, STATE_DIM:] = 0
    with torch.no_grad():
        q_seen = net(*batch)
        q_blind = net(blind_state, history, history_mask, actions, action_mask)
    assert not torch.equal(q_seen, q_blind)


# catches: a block that names the wrong cards or the wrong owner once it is in the batch
# (flatten order, column order, or the aside in a rival column).
def test_batch_block_decodes_to_the_real_hands():
    batch, _, _, rival_grids = fixed_batch()
    state = batch[0].numpy()
    for row in range(BATCH_SIZE):
        block = state[row, STATE_DIM:].reshape(-1, ORACLE_OWNERS)
        assert np.array_equal(block[:, : NUM_PLAYERS - 1], rival_grids[row])
        # 4p1d deals the whole deck, so the aside column and the unused columns stay empty.
        assert not block[:, NUM_PLAYERS - 1 :].any()
