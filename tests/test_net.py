"""
Gates for the M3 control Q-net (stage plan specialist_explore, stage 2 `net + gates`).

Every gate runs on decisions from real dealt hands, because real decisions have different numbers
of legal actions and different history lengths, which is what padding and masking must handle.

Batch: collated rows equal the encode_decision rows they came from; padding is zero and masked.
Shapes: the same in all six configs; the parameter count is the spec's.
Sizes (stage 5, spec part 16): QNet() is still the control, weight for weight; each arm shape
has the weight count the spec's formula gives. The shape, masking, gradient and overfit gates run
on the control and on every arm shape (stage 5 piece 9a).
Masking: padded action rows and masked history rows cannot change a real Q.
Batch independence: a decision's Q is the same alone and inside a batch, within rounding.
Loss: an untrained net starts near mean(return^2); only the taken action's Q gets gradient; every
parameter gets gradient.
Training: the same seed gives the same losses; eval passes repeat exactly; the net can memorize
8 decisions.
Classifier head (set 9, spec part 18): the HL-Gauss labels are the spec's rows; Q is
2 P(1st) + P(2nd) from the head's own probabilities; the loss reads only the taken action; the
net fits a batch down to the labels' own entropy, the lowest the loss can go.
Match head (specialist_arms, step 3): Q is the blend of the three outputs, each with its own weight;
a plain net loaded into a match net keeps its predictions at any match score; the loss adds the
three errors of the taken action, with win's weight on win alone; the loss to beat keeps the three
targets apart.
"""

import hashlib
import math
import random

import pytest
import torch

from stacker.cards import CONFIGS
from stacker.encode import (
    ACTION_DIM,
    HISTORY_WINDOW,
    MATCH_SCORES_DIM,
    MOVE_DIM,
    STATE_DIM,
    encode_decision,
)
from stacker.game import new_hand, play_out
from stacker.net import (
    DEFAULT_HIDDEN_LAYERS,
    DEFAULT_HISTORY_HIDDEN,
    DEFAULT_MLP_WIDTH,
    HEAD_CLASSIFIER,
    HEAD_MATCH,
    QNet,
    collate_decisions,
    hl_gauss_labels,
    load_plain_weights,
    match_loss,
    no_learning_loss,
    placement_loss,
    q_loss,
)

# Dev seed for dealing hands and creating nets (rule 2: seeds >= 10 outside confirm runs).
DEV_SEED = 10
# Decisions per test batch: the first ones of a hand, so some history rows are still padding.
BATCH_SIZE = 8
# Total parameters of the control net (stage plan, Mode 2 spec part 5).
SPEC_PARAMETER_COUNT = 2_323_457
# Seed of the stage 4 control run, and the SHA-256 of that run's untrained weights: its
# checkpoint_000000.pt, hashed by weights_fingerprint below (each weight's name, then its
# float32 bytes, in state_dict order). The file is in runs/, which git ignores, so the gate
# carries the hash instead of the file.
CONTROL_SEED = 20
CONTROL_INITIAL_WEIGHTS_SHA256 = "25ca2e24c4132da0e52da47af791bc4b45cb9e568a384d5cac36246e264ce32d"
# The arm shapes of stage 5 as (width, hidden_layers, history_hidden), each with its weight count
# from spec part 16: 4D(113 + D) + 8D + (D + 2114)W + (L - 1)(W^2 + W) + W + 1.
ARM_SHAPE_PARAMETER_COUNTS = (
    ((256, 5, 128), 961_793),
    ((1024, 5, 128), 6_619_649),
    ((512, 3, 128), 1_798_145),
    ((512, 5, 256), 2_644_481),
)
# Every net shape the gates run on: the control first, then the arm shapes. A size argument that
# reaches one layer but not the next only shows at a shape where that size differs.
CONTROL_SHAPE = (DEFAULT_MLP_WIDTH, DEFAULT_HIDDEN_LAYERS, DEFAULT_HISTORY_HIDDEN)
NET_SHAPES = [CONTROL_SHAPE]
for arm_shape, _ in ARM_SHAPE_PARAMETER_COUNTS:
    NET_SHAPES.append(arm_shape)
# Largest allowed gap between a decision's Q alone and in a batch. A different batch shape
# changes the order of float additions, so the two differ by rounding (about 1e-8), not exactly 0.
BATCH_TOLERANCE = 1e-6
# One made-up return per decision of the test batch, covering every placement score.
FIXED_RETURNS = (2.0, 1.0, 0.0, 0.0, 2.0, 1.0, 0.0, 0.0)
# An untrained net's Q is near 0, so its loss is near mean(return^2); this is how near.
INITIAL_LOSS_TOLERANCE = 0.1
# Steps compared in the determinism gate.
DETERMINISM_STEPS = 5
# The overfit gate uses Adam at a fixed rate, whatever the run trains with: it checks the net
# can fit one batch, not the run's settings.
OVERFIT_STEPS = 200
OVERFIT_LEARNING_RATE = 1e-3
OVERFIT_LOSS_CEILING = 1e-3
# The mixed-batch gate: which decisions of each config's dev hand it takes. The first has no history,
# the other has a full lap of it at every table size.
MIXED_DECISION_INDEXES = (0, 12)
# Their made-up returns, dealt out in turn, and how near each Q must come to its own.
MIXED_RETURNS = (2.0, 0.0, 1.0)
MIXED_SCORE_TOLERANCE = 0.05
# The classifier's labels for returns 0, 1 and 2, as (neither, 2nd, 1st), from spec part 18
# (sigma 0.75, bins one point wide around 0, 1, 2), rounded to 3 decimals; hence the tolerance.
HL_GAUSS_ROWS = (
    (0.663, 0.308, 0.030),
    (0.241, 0.519, 0.241),
    (0.030, 0.308, 0.663),
)
LABEL_TOLERANCE = 1e-3
# Made-up logits for the hand-set Q gate, (neither, 2nd, 1st): all three different, so swapping
# any two classes changes Q.
HAND_SET_LOGITS = (0.5, -1.0, 1.5)
# The match head's three outputs (points, Elo, win) and a blend, made up for the hand-set Q gate.
# All weights differ and all outputs differ, so any weight on the wrong output changes Q.
HAND_SET_OUTPUTS = (1.0, -2.0, 4.0)
HAND_SET_BLEND = (0.5, 0.2, 0.3)
# Total parameters of a match net at the arms' width (specialist_arms, step 3 spec, part 2).
MATCH_NET_WIDTH = 1024
MATCH_NET_PARAMETER_COUNT = 6_662_659
# A small shape for the loading gate, (width, hidden_layers, history_hidden).
LOADING_SHAPE = (64, 3, 32)
# Points per hand, 2 + 1, shared by 4 seats: how far the Elo and win outputs start below points.
SPEC_MEAN_POINTS = 0.75
# How close the classifier must get to the labels' mean entropy in the overfit gate.
CLASSIFIER_OVERFIT_GAP = 0.02
# A 3-decision batch with 2 actions each, for the known-value loss gate: made-up logits
# [3, 2, 3], one return of each score, and taken columns that are not all the same.
KNOWN_LOGITS = (
    ((0.2, -0.4, 1.1), (1.5, 0.3, -0.7)),
    ((-1.0, 0.8, 0.1), (0.6, 0.6, -0.2)),
    ((0.9, -0.3, 0.4), (-0.5, 1.2, 0.7)),
)
KNOWN_TAKEN = (1, 0, 1)
KNOWN_RETURNS = (0.0, 1.0, 2.0)
# Spec part 18's bin edges and sigma, restated here so the expected value does not use the
# code under test.
SPEC_EDGES = (-0.5, 0.5, 1.5, 2.5)
SPEC_SIGMA = 0.75
KNOWN_LOSS_TOLERANCE = 1e-5
# A 2-decision batch with 2 actions each for the match loss: made-up outputs [2, 2, 3] in the order
# points, Elo, win. The played action's three errors are 1, 2, 3 and then 2, 0, 1.
MATCH_KNOWN_OUTPUTS = (
    ((9.0, 9.0, 9.0), (2.0, 1.0, 4.0)),
    ((2.0, 0.5, -1.0), (7.0, 7.0, 7.0)),
)
MATCH_KNOWN_TAKEN = (1, 0)
MATCH_KNOWN_TARGETS = ((1.0, -1.0, 1.0), (0.0, 0.5, 0.0))


def real_decisions(num_players):
    """
    Plays one dev hand with random legal actions and encodes every decision of it.
    Returns a list of (state, history, mask, action_matrix) tuples from encode_decision, in play
    order: the first has no history, later ones have full windows.
    """
    decisions = []

    def recording_agent(observation, actions, rng):
        decisions.append(encode_decision(observation, actions))
        return rng.choice(actions)

    rng = random.Random(DEV_SEED)
    state = new_hand(num_players, rng)
    play_out(state, [recording_agent] * num_players, rng)
    return decisions


def fixed_batch():
    """
    The batch most gates use: the first BATCH_SIZE decisions of a 4-player hand, collated.
    Returns (decisions, batch, taken_index, returns): decisions is the uncollated list; batch is
    collate_decisions' 5-tuple; taken_index int64 [B] names each decision's last real action, so
    the taken columns differ between rows; returns float32 [B] is FIXED_RETURNS.
    """
    decisions = real_decisions(4)[:BATCH_SIZE]
    batch = collate_decisions(decisions)
    action_mask = batch[4]
    taken_index = action_mask.sum(dim=1) - 1
    returns = torch.tensor(FIXED_RETURNS)
    return decisions, batch, taken_index, returns


def seeded_net(shape=CONTROL_SHAPE):
    """
    A QNet whose starting weights are fixed by DEV_SEED.
    shape: (width, hidden_layers, history_hidden); the control by default.
    """
    width, hidden_layers, history_hidden = shape
    torch.manual_seed(DEV_SEED)
    return QNet(width=width, hidden_layers=hidden_layers, history_hidden=history_hidden)


def training_losses(steps, shape=CONTROL_SHAPE):
    """
    Trains a fresh seeded net of the given shape on the fixed batch for `steps` steps.
    Returns the list of loss values (floats), one per step, each measured before its update.
    """
    _, batch, taken_index, returns = fixed_batch()
    net = seeded_net(shape)
    optimizer = torch.optim.Adam(net.parameters(), lr=OVERFIT_LEARNING_RATE)
    losses = []
    for _ in range(steps):
        loss = q_loss(net(*batch), taken_index, returns)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    return losses


def test_collated_rows_equal_their_encoded_rows():
    decisions, batch, _, _ = fixed_batch()
    state, history, history_mask, actions, action_mask = batch

    for index, decision in enumerate(decisions):
        decision_state, decision_history, decision_mask, action_matrix = decision
        assert (state[index].numpy() == decision_state).all()
        assert (history[index].numpy() == decision_history).all()
        assert (history_mask[index].numpy() == decision_mask).all()

        # Real actions sit at the front, unchanged; everything after them is zero and masked.
        num_actions = len(action_matrix)
        assert (actions[index, :num_actions].numpy() == action_matrix).all()
        assert (actions[index, num_actions:] == 0).all()
        assert action_mask[index, :num_actions].all()
        assert not action_mask[index, num_actions:].any()

    # The batch really has padding, so the lines above checked something.
    assert not action_mask.all()


@pytest.mark.parametrize("shape", NET_SHAPES)
def test_shapes_are_the_same_in_every_config(shape):
    # catches (arm shapes): a summary size that the LSTM uses but the MLP's input does not.
    net = seeded_net(shape)
    history_hidden = shape[2]
    for num_players in CONFIGS:
        decisions = real_decisions(num_players)[:BATCH_SIZE]
        max_actions = 0
        for decision in decisions:
            max_actions = max(max_actions, len(decision[3]))

        batch = collate_decisions(decisions)
        state, history, history_mask, actions, action_mask = batch
        assert state.shape == (BATCH_SIZE, STATE_DIM)
        assert history.shape == (BATCH_SIZE, HISTORY_WINDOW, MOVE_DIM)
        assert history_mask.shape == (BATCH_SIZE, HISTORY_WINDOW)
        assert actions.shape == (BATCH_SIZE, max_actions, ACTION_DIM)
        assert action_mask.shape == (BATCH_SIZE, max_actions)

        history_summary = net.summarize_history(history, history_mask)
        assert history_summary.shape == (BATCH_SIZE, history_hidden)
        assert net(*batch).shape == (BATCH_SIZE, max_actions)


def test_parameter_count_matches_the_spec():
    total = 0
    for parameter in QNet().parameters():
        total += parameter.numel()
    assert total == SPEC_PARAMETER_COUNT


def weights_fingerprint(net):
    """SHA-256 over every weight of the net: its name, then its bytes, in state_dict order."""
    digest = hashlib.sha256()
    for name, weights in net.state_dict().items():
        digest.update(name.encode())
        digest.update(weights.numpy().tobytes())
    return digest.hexdigest()


def test_default_net_is_the_stage_4_control():
    # QNet() draws its starting weights from torch's global stream. If making the sizes
    # arguments changed a default or the order the layers are created in, these weights differ
    # from the ones the stage 4 control run started from.
    torch.manual_seed(CONTROL_SEED)
    assert weights_fingerprint(QNet()) == CONTROL_INITIAL_WEIGHTS_SHA256


def test_each_arm_shape_has_the_spec_parameter_count():
    # An argument that is ignored, or that reaches the wrong layer, gives a different count.
    for shape, expected_count in ARM_SHAPE_PARAMETER_COUNTS:
        width, hidden_layers, history_hidden = shape
        net = QNet(width=width, hidden_layers=hidden_layers, history_hidden=history_hidden)
        total = 0
        for parameter in net.parameters():
            total += parameter.numel()
        assert total == expected_count


@pytest.mark.parametrize("shape", NET_SHAPES)
def test_padded_actions_cannot_change_a_real_q(shape):
    _, batch, _, _ = fixed_batch()
    state, history, history_mask, actions, action_mask = batch
    net = seeded_net(shape)

    with torch.no_grad():
        q_before = net(*batch)

        # Fill every padded action row with ones: no real Q may move, not even by rounding.
        padded_changed = actions.clone()
        padded_changed[~action_mask] = 1.0
        q_after = net(state, history, history_mask, padded_changed, action_mask)
        assert torch.equal(q_before, q_after)
        assert (q_before[~action_mask] == 0).all()

        # Control: the net does read real actions. Change them and the Q values move.
        real_changed = actions.clone()
        real_changed[action_mask] += 1.0
        q_real_changed = net(state, history, history_mask, real_changed, action_mask)
        assert not torch.equal(q_before, q_real_changed)


@pytest.mark.parametrize("shape", NET_SHAPES)
def test_masked_history_cannot_change_q(shape):
    _, batch, _, _ = fixed_batch()
    state, history, history_mask, actions, action_mask = batch
    net = seeded_net(shape)
    # Early decisions have padded history rows, so there is something to corrupt.
    assert not history_mask.all()

    with torch.no_grad():
        q_before = net(*batch)

        padded_changed = history.clone()
        padded_changed[~history_mask] = 1.0
        q_after = net(state, padded_changed, history_mask, actions, action_mask)
        assert torch.equal(q_before, q_after)

        # Control: the net does read real history. Change it and the Q values move.
        real_changed = history.clone()
        real_changed[history_mask] += 1.0
        q_real_changed = net(state, real_changed, history_mask, actions, action_mask)
        assert not torch.equal(q_before, q_real_changed)


def test_window_zero_scores_as_if_the_summary_were_zero():
    # catches: z built by running the LSTM on a zero row, which leaks its biases into z.
    torch.manual_seed(DEV_SEED)
    net = QNet()
    batch_size, num_actions = 3, 4
    state = torch.rand(batch_size, STATE_DIM)
    actions = torch.rand(batch_size, num_actions, ACTION_DIM)
    action_mask = torch.ones(batch_size, num_actions, dtype=torch.bool)
    no_history = torch.zeros(batch_size, 0, MOVE_DIM)
    no_history_mask = torch.zeros(batch_size, 0, dtype=torch.bool)

    q_values = net(state, no_history, no_history_mask, actions, action_mask)

    # The MLP by hand on [0; s; a]: the summary block of the input is all zeros.
    zero_summary = torch.zeros(batch_size, num_actions, DEFAULT_HISTORY_HIDDEN)
    state_per_action = state.unsqueeze(1).expand(-1, num_actions, -1)
    by_hand = net.mlp(torch.cat([zero_summary, state_per_action, actions], dim=-1)).squeeze(-1)
    assert torch.equal(q_values, by_hand)


def test_q_is_the_same_alone_and_in_a_batch():
    decisions, batch, _, _ = fixed_batch()
    net = seeded_net()

    with torch.no_grad():
        q_batch = net(*batch)
        for index, decision in enumerate(decisions):
            q_alone = net(*collate_decisions([decision]))[0]
            num_actions = len(q_alone)
            gap = (q_alone - q_batch[index, :num_actions]).abs().max()
            assert gap < BATCH_TOLERANCE


def test_initial_loss_is_near_mean_squared_return():
    _, batch, taken_index, returns = fixed_batch()
    net = seeded_net()

    with torch.no_grad():
        loss = q_loss(net(*batch), taken_index, returns)
    # If Q were exactly 0 the loss would be mean(return^2). A much larger or smaller start
    # means a wrong output scale or a wrong target.
    mean_squared_return = (returns**2).mean()
    assert abs(loss - mean_squared_return) < INITIAL_LOSS_TOLERANCE


def test_only_the_taken_q_gets_gradient():
    _, batch, taken_index, returns = fixed_batch()
    net = seeded_net()

    q_values = net(*batch)
    # q_values is computed, not a parameter, so torch keeps its gradient only when asked.
    q_values.retain_grad()
    q_loss(q_values, taken_index, returns).backward()

    taken_cells = torch.zeros_like(q_values, dtype=torch.bool)
    taken_cells[torch.arange(BATCH_SIZE), taken_index] = True
    assert (q_values.grad[taken_cells] != 0).all()
    assert (q_values.grad[~taken_cells] == 0).all()


@pytest.mark.parametrize("shape", NET_SHAPES)
def test_every_parameter_gets_gradient(shape):
    # catches (depth 3): layers built but skipped by the forward pass.
    _, batch, taken_index, returns = fixed_batch()
    net = seeded_net(shape)
    q_loss(net(*batch), taken_index, returns).backward()

    # A parameter with no gradient is cut off from the loss and would never train.
    for name, parameter in net.named_parameters():
        assert parameter.grad is not None, name
        assert parameter.grad.abs().sum() > 0, name


def test_same_seed_gives_identical_losses():
    assert training_losses(DETERMINISM_STEPS) == training_losses(DETERMINISM_STEPS)


def test_eval_passes_are_bit_identical():
    _, batch, _, _ = fixed_batch()
    net = seeded_net()

    with torch.no_grad():
        net.eval()
        q_first = net(*batch)
        q_second = net(*batch)
        assert torch.equal(q_first, q_second)

        # The net has no dropout or normalization layers, so train mode computes the same thing.
        net.train()
        assert torch.equal(q_first, net(*batch))


@pytest.mark.parametrize("shape", NET_SHAPES)
def test_net_can_memorize_eight_decisions(shape):
    # A net that cannot drive the loss to about 0 on 8 fixed decisions has a broken path
    # somewhere between its inputs, its output and the loss.
    losses = training_losses(OVERFIT_STEPS, shape)
    assert losses[-1] < OVERFIT_LOSS_CEILING


def test_net_can_memorize_a_batch_of_all_six_configs():
    # catches: configs that break each other in one batch, such as a returns shape that averages
    # every decision against every score, or rows mixed up while padding to the longest move list.
    decisions = []
    returns = []
    for num_players in CONFIGS:
        hand_decisions = real_decisions(num_players)
        for decision_index in MIXED_DECISION_INDEXES:
            decisions.append(hand_decisions[decision_index])
            returns.append(MIXED_RETURNS[len(returns) % len(MIXED_RETURNS)])
    batch = collate_decisions(decisions)
    taken_index = batch[4].sum(dim=1) - 1

    net = seeded_net()
    optimizer = torch.optim.Adam(net.parameters(), lr=OVERFIT_LEARNING_RATE)
    for _ in range(OVERFIT_STEPS):
        loss = q_loss(net(*batch), taken_index, torch.tensor(returns))
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # Each decision is checked alone: scored by itself, it gives its own return.
    with torch.no_grad():
        for decision, hand_return in zip(decisions, returns):
            q_alone = net(*collate_decisions([decision]))[0]
            assert abs(q_alone[-1].item() - hand_return) < MIXED_SCORE_TOLERANCE


def test_hl_gauss_label_rows():
    # catches: a wrong sigma, bin edges off by half a bin, or labels not rescaled to sum to 1.
    labels = hl_gauss_labels(torch.tensor([0.0, 1.0, 2.0]))
    for row_index in range(len(HL_GAUSS_ROWS)):
        for class_index in range(len(HL_GAUSS_ROWS[row_index])):
            expected = HL_GAUSS_ROWS[row_index][class_index]
            assert abs(labels[row_index, class_index].item() - expected) < LABEL_TOLERANCE
    assert torch.allclose(labels.sum(dim=1), torch.ones(3))


def test_classifier_q_from_hand_set_logits():
    # catches: the classes in the wrong order, softmax over the actions instead of the classes,
    # or the action mask dropped.
    _, batch, _, _ = fixed_batch()
    torch.manual_seed(DEV_SEED)
    net = QNet(head=HEAD_CLASSIFIER)

    # With the last layer's weights at 0, every action's logits are its bias: HAND_SET_LOGITS.
    last_layer = net.mlp[-1]
    with torch.no_grad():
        last_layer.weight.zero_()
        last_layer.bias.copy_(torch.tensor(HAND_SET_LOGITS))
        q_values = net(*batch)

    # The expected Q, worked out with plain math: softmax, then 2 P(1st) + 1 P(2nd).
    exponentials = []
    for logit in HAND_SET_LOGITS:
        exponentials.append(math.exp(logit))
    total = sum(exponentials)
    expected_q = 2 * exponentials[2] / total + exponentials[1] / total

    action_mask = batch[4]
    real_q = q_values[action_mask]
    assert torch.allclose(real_q, torch.full_like(real_q, expected_q))
    assert (q_values[~action_mask] == 0).all()


def test_match_q_is_the_blend_of_the_three_outputs():
    # catches: a blend weight on the wrong output, the action mask dropped, or a net whose size is
    # not the spec's.
    _, batch, _, _ = fixed_batch()
    state, history, history_mask, actions, action_mask = batch
    # A match net's state ends with the match scores; their values do not matter here.
    match_state = torch.cat([state, torch.zeros(BATCH_SIZE, MATCH_SCORES_DIM)], dim=1)
    net = QNet(width=MATCH_NET_WIDTH, head=HEAD_MATCH, match_blend=HAND_SET_BLEND)

    total = 0
    for parameter in net.parameters():
        total += parameter.numel()
    assert total == MATCH_NET_PARAMETER_COUNT

    # With the last layer's weights at 0, every action's outputs are its bias: HAND_SET_OUTPUTS.
    last_layer = net.mlp[-1]
    with torch.no_grad():
        last_layer.weight.zero_()
        last_layer.bias.copy_(torch.tensor(HAND_SET_OUTPUTS))
        q_values = net(match_state, history, history_mask, actions, action_mask)

    # 0.5 * 1 + 0.2 * -2 + 0.3 * 4 = 1.3
    expected_q = 0.0
    for output_index in range(len(HAND_SET_OUTPUTS)):
        expected_q += HAND_SET_BLEND[output_index] * HAND_SET_OUTPUTS[output_index]

    real_q = q_values[action_mask]
    assert torch.allclose(real_q, torch.full_like(real_q, expected_q))
    assert (q_values[~action_mask] == 0).all()


def test_loaded_match_net_predicts_like_the_plain_net():
    # catches: points estimates that change with the match scores, action weights left in the
    # plain net's columns, a layer not copied, or Elo and win not starting 0.75 below points.
    _, batch, _, _ = fixed_batch()
    state, history, history_mask, actions, action_mask = batch
    plain_net = seeded_net(LOADING_SHAPE)
    width, hidden_layers, history_hidden = LOADING_SHAPE
    match_net = QNet(
        width=width,
        hidden_layers=hidden_layers,
        history_hidden=history_hidden,
        head=HEAD_MATCH,
        match_blend=HAND_SET_BLEND,
    )
    load_plain_weights(match_net, plain_net)

    # Random numbers in all 40 score cells: any score weight that is not 0 shows.
    match_state = torch.cat([state, torch.rand(BATCH_SIZE, MATCH_SCORES_DIM)], dim=1)
    with torch.no_grad():
        plain_q = plain_net(*batch)[action_mask]
        outputs = match_net.head_outputs(match_state, history, history_mask, actions)[action_mask]

    # The plain net does tell actions apart, so equal predictions mean something.
    assert plain_q.std() > BATCH_TOLERANCE * 100
    expected = torch.stack([plain_q, plain_q - SPEC_MEAN_POINTS, plain_q - SPEC_MEAN_POINTS], dim=1)
    assert torch.allclose(outputs, expected, rtol=0, atol=BATCH_TOLERANCE)


def test_placement_loss_reads_only_the_taken_action():
    # catches: the gather on the wrong axis, or the taken index ignored.
    _, batch, taken_index, returns = fixed_batch()
    action_mask = batch[4]
    logits = torch.randn(action_mask.shape[0], action_mask.shape[1], 3, requires_grad=True)
    placement_loss(logits, taken_index, returns).backward()

    # Per action, did any of its three logits get a gradient? [B, K]
    action_has_gradient = logits.grad.abs().sum(dim=2) > 0
    taken_cells = torch.zeros_like(action_mask)
    taken_cells[torch.arange(BATCH_SIZE), taken_index] = True
    assert torch.equal(action_has_gradient, taken_cells)


def test_classifier_fits_a_batch_down_to_the_label_entropy():
    # catches: a broken path from the logits to the loss, which leaves the loss near ln 3.
    _, batch, taken_index, returns = fixed_batch()
    torch.manual_seed(DEV_SEED)
    net = QNet(head=HEAD_CLASSIFIER)
    optimizer = torch.optim.Adam(net.parameters(), lr=OVERFIT_LEARNING_RATE)
    state, history, history_mask, actions, _ = batch
    for _ in range(OVERFIT_STEPS):
        loss = placement_loss(
            net.head_outputs(state, history, history_mask, actions), taken_index, returns
        )
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    # A smoothed label is never one class, so the lowest loss is its entropy, not 0.
    labels = hl_gauss_labels(returns)
    mean_entropy = -(labels * labels.log()).sum(dim=1).mean().item()
    assert loss.item() - mean_entropy < CLASSIFIER_OVERFIT_GAP


def normal_cdf(value):
    """The standard normal's cumulative probability at value, from the error function."""
    return 0.5 * (1 + math.erf(value / math.sqrt(2)))


def test_placement_loss_matches_a_hand_worked_value():
    # catches: the loss trained on other labels than HL-Gauss (one-hot, unrenormalized), or a
    # sum or a mean over the wrong axis.
    logits = torch.tensor(KNOWN_LOGITS)
    taken_index = torch.tensor(KNOWN_TAKEN)
    returns = torch.tensor(KNOWN_RETURNS)

    # The expected loss in plain math: per decision, the label is the normal's mass in each
    # bin, rescaled to sum to 1; the loss is -sum(label * log softmax(taken logits)).
    total = 0.0
    for decision in range(len(KNOWN_TAKEN)):
        edge_cdf = []
        for edge in SPEC_EDGES:
            edge_cdf.append(normal_cdf((edge - KNOWN_RETURNS[decision]) / SPEC_SIGMA))
        inside_mass = edge_cdf[-1] - edge_cdf[0]
        taken_logits = KNOWN_LOGITS[decision][KNOWN_TAKEN[decision]]
        log_normalizer = 0.0
        for logit in taken_logits:
            log_normalizer += math.exp(logit)
        log_normalizer = math.log(log_normalizer)
        for class_index in range(len(taken_logits)):
            label = (edge_cdf[class_index + 1] - edge_cdf[class_index]) / inside_mass
            total -= label * (taken_logits[class_index] - log_normalizer)
    expected = total / len(KNOWN_TAKEN)

    loss = placement_loss(logits, taken_index, returns).item()
    assert abs(loss - expected) < KNOWN_LOSS_TOLERANCE


def test_match_loss_matches_a_hand_worked_value():
    # catches: one of the three errors missing, another move's outputs read, two outputs swapped,
    # the errors averaged instead of added, or win's weight on another output.
    outputs = torch.tensor(MATCH_KNOWN_OUTPUTS)
    taken_index = torch.tensor(MATCH_KNOWN_TAKEN)
    targets = torch.tensor(MATCH_KNOWN_TARGETS)

    # Decision 1 is off by 1 on points, 2 on Elo and 3 on win: 1 + 4 + 0.7 * 9 = 11.3.
    # Decision 2 is off by 2, 0 and 1: 4 + 0 + 0.7 * 1 = 4.7. Their average is 8.
    loss = match_loss(outputs, taken_index, targets, win_loss_weight=0.7).item()
    assert abs(loss - 8.0) < KNOWN_LOSS_TOLERANCE

    # With no weight given, win counts 1: (1 + 4 + 9) and (4 + 0 + 1) average 9.5.
    default_loss = match_loss(outputs, taken_index, targets).item()
    assert abs(default_loss - 9.5) < KNOWN_LOSS_TOLERANCE


def test_no_learning_loss_keeps_the_three_targets_apart():
    # catches: the three targets pooled into one variance, or win's weight left out. Pooled, the
    # gaps between the targets' averages would count as something to learn.
    # Two hands: points 0 and 2 (variance 1), Elo -3 and 3 (variance 9), win 10 and 14 (variance
    # 4). With win at 0.7: 1 + 9 + 2.8 = 12.8.
    targets = torch.tensor(((0.0, -3.0, 10.0), (2.0, 3.0, 14.0)))
    assert abs(no_learning_loss(targets, win_loss_weight=0.7) - 12.8) < KNOWN_LOSS_TOLERANCE
