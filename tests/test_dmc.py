"""
Gates for the M3 Deep Monte-Carlo loop (stage plan specialist_explore, stage 3 `DMC loop`,
pieces 2-6 one process, pieces 8-10 many processes).

The pick: a forced turn never calls the net; epsilon 0 takes the highest Q; epsilon 1 is uniform.
The pick with scores: the scores are the net's own, in legal-action order, and only come back when
the net made the pick.
The close late choices: a choice is played out at 25 unseen cards and a 0.098 gap, not past
either; the gap is between the two highest scores, and the move the net plays is never named.
The samples: every decision of a hand is stored, forced ones included; each stored action row is
the action that was played; each return is the deciding seat's own final score.
The extra rows (ExIt arm): turning them on leaves the hand and its own samples as they were; each
one is the tried move with the score its seat gets when the whole hand is played again that way.
The ExIt switch: with it on, an actor plays the control's hands and adds the extra rows each
hand's own stream gives; train hands it to every actor and logs how many extra rows came in.
The ExIt command line: the arm and its control reach train with the same settings but for ExIt;
the script refuses the arm if anything else differs, and a start net with no arm tag.
The match command line: a match arm and its control reach train with the same settings but for the
match ones; a mistyped setting, a bad blend or a win weight with no blend is refused.
The match run: train starts from the plain net's weights, hands the blend to the workers' net, and
uses win's loss weight in every update and in the log.
The match net's play: with a points-only blend it plays the plain net's hand move for move, in
self-play and as a saved checkpoint; each of its samples holds the scores as that seat sees them and
that seat's three targets; an actor with a match net plays whole matches, hand after hand;
net_q_values gives the plain net's values.
The match net's update: each of its three outputs moves to its own target, and win's loss weight
reaches the loss.
The batch: one action row per sample (K = 1), returns with one axis.
The update: the loss falls on a fixed batch; one step moves every parameter; a gradient longer
than MAX_GRAD_NORM is cut to exactly that length; gradients left from an earlier update are
cleared first.
The optimizer: build_optimizer gives the optimizer and the rate it was asked for, with the
spec's other settings (part 17), and refuses a name it does not know. AdamW shrinks the weight
matrices and leaves biases, norm gains and single learned vectors alone.
The transformer run: a saved transformer plays the same after loading; train gives the learner and
both kinds of actor the same transformer, and every update its clip, decay and part size; a run
can continue from it, but not with another shape or decay.
The transformer command line: --net transformer brings its agreed start settings, every flag reaches
the config and train, a flag or arm of the MLP is refused, and an arm trains on as it was.
The arm arguments: train hands its sizes to both nets, its optimizer name and rate to the
learner, and its epsilon to every actor.
The learning-rate ramp: the optimizer holds 10% of the rate at the first update, climbs evenly to
all of it and stays there; with no ramp it holds the full rate throughout.
The loop: the same seed gives the same result; another seed does not; no sample is trained on
twice.
The streams: a training hand's rng name uses the seed, the actor and the hand number, and is
never the name of an evaluation stream. An actor's hands are the ones its stream names say.
Many processes: two actors both deliver samples, the actors' net ends equal to the learner's,
the last checkpoint holds the learner's weights, and a used run directory is refused.
The saved optimizer: a checkpoint and its optimizer file continue a run to the same weights.
The split: the training code never names the sealed deals; the script refuses seeds 0-2.
The device: on a machine with no CUDA GPU the script refuses --device cuda before it makes a run.
On a machine with one (teapot): an update on the GPU gives the CPU's loss, for a plain net and for a
match net, whose blended values also match; after a GPU run the learner is on the GPU, the actors'
net is on the CPU in shared memory with the same weights, and every checkpoint is held on the CPU.
Seeds start at 10: seeds 0-2 are kept for confirm runs.
"""

import argparse
import copy
import functools
import inspect
import json
import math
import multiprocessing
import os
import pickle
import random
import shutil
import statistics
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
from helpers import parse_cards
from test_net import DEV_SEED, real_decisions, seeded_net
from test_transformer_net import mixed_batch

# scripts/ is not a package, so the folder goes on the import path for its scripts.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import br_loss_scale  # noqa: E402
import train_dmc  # noqa: E402

from stacker.cards import CONFIGS
from stacker.decision_table import net_q_values
from stacker.dmc import (
    CONTROL_NET_CONFIG,
    EPSILON,
    FAST_ACTOR_HANDS,
    FIXED_POLICY_HEURISTIC,
    FIXED_POLICY_GREEDY,
    FIXED_POLICY_RANDOM,
    LEARNING_RATE,
    MAX_GRAD_NORM,
    MOVES_PER_HAND,
    NET_MLP,
    NET_TRANSFORMER,
    NUM_PLAYERS,
    RMSPROP_ALPHA,
    RMSPROP_EPS,
    RMSPROP_MOMENTUM,
    TRANSFORMER_SHAPE_KEYS,
    HandSlot,
    ReusePool,
    actor_loop,
    advance_slots,
    build_net,
    build_optimizer,
    checkpoint_agent,
    choose_action,
    choose_action_with_scores,
    choose_actions_batched,
    collate_samples,
    count_samples_by_config,
    draw_chair_seat,
    draw_num_players,
    fast_actor_loop,
    fixed_policy_agent,
    hand_stream_name,
    learner_step,
    load_checkpoint_net,
    make_shared_nets,
    pack_hand,
    unpack_hand,
    write_weights,
    moves_to_play_out,
    self_play_hand,
    shuffle_returns,
    train,
    train_one_process,
)
from stacker.encode import (
    ACTION_DIM,
    HISTORY_WINDOW,
    MATCH_SCORE_BITS,
    MATCH_SCORES_DIM,
    MOVE_DIM,
    STATE_DIM,
    STATE_PLAYERS,
    encode_action,
    encode_decision,
    unseen_cards,
)
from stacker.game import (
    PASS,
    HandState,
    apply_action,
    legal_actions,
    new_hand,
    observe,
    play_out,
    points,
)
from stacker.agents import greedy_agent, random_agent
from stacker.heuristic import heuristic_agent
from stacker.match_model import match_elo_table, match_targets, match_win_table
from stacker.net import HEAD_CLASSIFIER, HEAD_MATCH, HEAD_MSE, QNet, load_plain_weights
from stacker.oracle import ORACLE_GROUPS
from stacker.transformer_net import TransformerNet

# Batched-pick gate: copies of one dev hand's decisions, each copy with its own rngs, so the
# pool is large enough that both explore and greedy picks happen at epsilon 0.3. Pairs of
# decisions share an rng, as the decisions of one hand do across passes.
BATCHED_POOL_COPIES = 4
BATCHED_EPSILON = 0.3
DECISIONS_PER_RNG = 2
# Every real Q pushed far below 0, so a padded slot (Q 0) wins the argmax if the mask is lost.
NEGATIVE_BIAS = -100.0

# Close late choices: the agreed limits, written out here so a changed constant in dmc.py fails.
LAST_LATE_UNSEEN = 25
FIRST_EARLY_UNSEEN = 26
GAP_JUST_CLOSE = 0.0979
GAP_JUST_CLEAR = 0.0981
# Names the random stream of the extra rows' draws and play-outs in the tests.
EXIT_STREAM = "exit-test"
# The extra-row counts two hands report to train, and the running totals its log should show.
EXIT_COUNTS = (3, 5)
EXIT_RUNNING_TOTALS = [3, 8]
# The match net's hand: every seat has another score, so a score read for the wrong seat shows.
# A hand pays 3 points in all, so a real match's scores always add up to a multiple of 3.
UNEVEN_MATCH_SCORES = (5, 0, 3, 1)
# Win's loss weight in the match net's update test: not 1, so a weight that gets lost shows.
TEST_WIN_LOSS_WEIGHT = 0.7
# All weight on the points output: Q is then the points estimate alone.
POINTS_ONLY_BLEND = (1.0, 0.0, 0.0)
# Another blend, points and win at a quarter and three quarters; exact as 32-bit floats.
# A small transformer, every size off its default, so a size lost on the way shows.
SMALL_TRANSFORMER = {
    "width": 32,
    "num_layers": 2,
    "num_heads": 2,
    "feed_forward_width": 48,
    "q_head_width": 40,
}
TRANSFORMER_WINDOW = 20
# The transformer run's training settings in these tests, off their defaults too.
TEST_WEIGHT_DECAY = 0.05
TEST_GRAD_CAP = 2.5
TEST_PART_SIZE = 7
MATCH_ARM_BLEND = (0.25, 0.0, 0.75)
# The wider input sums in another order, so Q moves by float32 rounding, about 1e-7.
MATCH_Q_TOLERANCE = 1e-5

# Lockstep gate: 8 hands of one actor's stream, at the batched gate's epsilon so both explore
# and greedy picks happen.
LOCKSTEP_HANDS = 8
LOCKSTEP_SEED = 10
LOCKSTEP_ACTOR = 0

# Fast-actor gate: two real actor processes on the CPU, a few slots each, read until 24 hands.
FAST_GATE_ACTORS = 2
FAST_GATE_HANDS = 4
FAST_GATE_ITEMS = 24
FAST_GATE_TIMEOUT_SECONDS = 60

# Fast-run gate: enough updates that an actor stuck on update 0 lags by far more than a
# working one, whose lag is bounded by the hands waiting in the queue.
FAST_RUN_UPDATES = 20

# A rate that is not the control's 1e-4, so a rate that build_optimizer drops shows up.
ARM_LEARNING_RATE = 3e-4
# An arm net for the pass-through gate: width 256, 3 hidden layers and summary size 256, all
# off the control. Its weight count from spec part 16: 379,904 (LSTM) + 606,720 + 2 x 65,792
# + 257.
ARM_WIDTH = 256
ARM_HIDDEN_LAYERS = 3
ARM_HISTORY_HIDDEN = 256
ARM_PARAMETER_COUNT = 1_118_465
# The same arm net with the classifier head: its last layer has 3 outputs instead of 1, so 2 more
# rows of ARM_WIDTH weights and 2 more biases.
ARM_CLASSIFIER_PARAMETER_COUNT = ARM_PARAMETER_COUNT + 2 * (ARM_WIDTH + 1)
# An untrained classifier's loss on real samples is within this of ln 3 (spec part 18).
CLASSIFIER_INITIAL_LOSS_TOLERANCE = 0.01
# The whole-hand window arm (decision log 2026-11-22).
ARM_HISTORY_WINDOW = 96
# Arm tag of the script gate's tiny run; it ends the run directory's name.
SCRIPT_ARM_TAG = "script-flags-gate"
# Run name of that gate's base: a tiny control run made just before the arm.
SCRIPT_BASE_RUN = "script-flags-gate-base"
# Legal actions of the decision the pick tests use.
PICK_NUM_ACTIONS = 5
# Hand-set Q for those actions: the highest is at index 3, not at either end.
PICK_Q_VALUES = (0.1, -0.4, 0.3, 0.9, 0.2)
PICK_BEST_INDEX = 3
# Uniform-pick test: 3,000 draws over 5 actions expect 600 each, standard deviation about 22.
# The band is about 4.5 standard deviations wide each way, and the rng is seeded.
UNIFORM_DRAWS = 3000
UNIFORM_COUNT_LOW = 500
UNIFORM_COUNT_HIGH = 700
# Scripted hand: one card per seat, seat 0 leads the highest card, so every turn is forced.
# Seat 0 plays and is out (2 points); seats 1, 2, 3 cannot beat it and pass; seat 1 leads the next
# round and is out (1 point). The deciding seats, in order, and the return each must get:
SCRIPTED_HANDS = ("2s", "5d", "4d", "3d")
SCRIPTED_SEATS = (0, 1, 2, 3, 1)
SCRIPTED_RETURNS = (2.0, 1.0, 0.0, 0.0, 1.0)
# Loss-falls test: repeated updates on one hand's samples. One-off run: 1.01 -> 0.007 in 30.
FIXED_BATCH_UPDATES = 30
FIXED_BATCH_LOSS_FRACTION = 0.1
# Clip test: returns are multiplied by this so the gradient is far longer than MAX_GRAD_NORM.
LARGE_RETURN_SCALE = 1000.0
CLIP_TOLERANCE = 1e-3
# Stale-gradient test: the value written into every stored gradient before the update. Over the
# net's 2.3 million weights that is a gradient about 1,500 long, far above a real one.
STALE_GRADIENT_VALUE = 1.0
STALE_GRADIENT_TOLERANCE = 1e-6
# Batch-in-parts test: how many full parts come before the last part of one sample, and the gap
# float rounding may leave between adding up the parts and doing the whole batch at once.
FULL_PARTS = 3
PARTS_TOLERANCE = 1e-4
# Determinism test: a small loop, about a second per run.
LOOP_UPDATES = 3
LOOP_SAMPLES_PER_UPDATE = 64
# Stream-name tests: any actor id and hand number; each is changed by one to get a neighbour.
STREAM_ACTOR = 3
STREAM_HAND = 7
# Actor-stream gate: actors compared, and the hands each plays before the stand-in queue stops it.
STREAM_GATE_ACTORS = 2
STREAM_GATE_HANDS = 2
# Mixed-config actor gate: at DEV_SEED this actor's first hands are 3p1d, 4p1d and 6p2d, so both
# deck counts. The test checks that they still cover both.
MIXED_GATE_ACTOR = 1
MIXED_GATE_HANDS = 3

# Match loop gate: this actor's first hands at DEV_SEED hold a tie at 6 or more that plays on, then
# a won match, then hands of the next match. The test checks that they still do.
MATCH_LOOP_ACTOR = 2
MATCH_LOOP_HANDS = 10
# Heuristic-chair gates: the seat the hand tests give the heuristic (any seat but 0 would do; 0
# leads more often, so a seat that is not first is the stricter case).
CHAIR_TEST_SEAT = 2
# Best-response layout for the fixed-seats test: seat 0 learns, the other 3 are frozen.
BR_LEARNING_SEAT = 0
BR_FIXED_SEATS = (1, 2, 3)
# Best-response actor gate: the frozen net gets its own weights and a history window unlike the
# learner's, so playing the learner's net or reading the frozen net at the learner's window
# changes the hands. The learner explores, so both of its pick branches run.
FROZEN_NET_SEED = 31
# Gate 6 (decision log 2026-12-02): hands the frozen net plays while the learner updates, and a
# learning rate high enough that each update clearly moves the learner.
FROZEN_GATE_HANDS = 100
FROZEN_GATE_LEARNING_RATE = 1e-2
FROZEN_WINDOW = 5
BR_GATE_EPSILON = 0.3
# Seat-draw test: 400 hand streams over 4 seats expect 100 each, standard deviation about 8.7.
# The band is about 4.6 standard deviations wide each way, and the streams are fixed.
CHAIR_DRAWS = 400
CHAIR_COUNT_LOW = 60
CHAIR_COUNT_HIGH = 140
# Two-actor smoke: a hand is about 70 decisions, so 256 samples take several hands and three
# such batches leave time for both actors to deliver. About 3 s, most of it process start.
SMOKE_ACTORS = 2
SMOKE_UPDATES = 3
SMOKE_SAMPLES_PER_UPDATE = 256
# The learning-rate ramp's run: it climbs over 4 updates and goes on for 2 more, at a rate that is
# not the default one.
RAMP_TEST_LENGTH = 4
RAMP_TEST_UPDATES = 6
RAMP_TEST_RATE = 3e-4
# train works the variance out in 32-bit floats; the test in Python's 64-bit ones.
VARIANCE_TOLERANCE = 1e-6
# The rng stream name train gives the label-shuffle control for this seed (spec part 13).
SHUFFLE_STREAM = f"shuffle:{DEV_SEED}"
# The largest variance a batch of returns can have: values lie in [0, 2], and the spread is
# widest with half at each end, (1 - 0)² = 1.
MAX_RETURN_VARIANCE = 1.0
# The files whose text must never name the sealed deals (rule 1), relative to the repo root.
REPO_ROOT = Path(__file__).resolve().parents[1]
TRAINING_CODE_FILES = ("src/stacker/dmc.py", "scripts/train_dmc.py")
# A test seed (rule 2: 0-2 are for confirm runs) and the run name the refused run would take.
REFUSED_SEED = 2
REFUSED_RUN_NAME = "gate_refused_test_seed"
# The largest gap allowed between one update's loss, or a match net's value of a move, on the GPU and
# on the CPU. The two do the same 32-bit sums in a different order, so the last digits differ; a
# wrong batch or a wrong net gives a gap thousands of times larger.
DEVICE_LOSS_TOLERANCE = 1e-5
# Marks a gate that needs a GPU. Checked when pytest collects the file.
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA GPU here")
# The run name a run refused for its device would take.
NO_GPU_RUN_NAME = "gate_refused_no_gpu"


def raising_net(*net_inputs):
    """Stands in for a QNet on turns where the net must not be called: fails the test if it is."""
    raise AssertionError("the net was called")


# self_play_hand reads the head to know whether the net wants the match scores; this one does not.
raising_net.head = HEAD_MSE


def fixed_q_net(q_row):
    """
    A stand-in for a QNet that ignores its inputs.
    q_row: sequence of K floats. Returns a function giving them as a float32 [1, K] tensor, the
    shape QNet.forward gives for a batch of one decision.
    """

    def net(*net_inputs):
        return torch.tensor([q_row])

    return net


def decision_with_actions(num_actions):
    """
    A real encoded decision cut down to its first num_actions legal actions.
    Returns (state, history, mask, action_matrix [num_actions, ACTION_DIM]).
    """
    for state, history, mask, action_matrix in real_decisions(NUM_PLAYERS):
        if len(action_matrix) >= num_actions:
            return state, history, mask, action_matrix[:num_actions]
    raise AssertionError(f"no decision with {num_actions} legal actions in the dev hand")


def dealt_hand_samples(num_players=NUM_PLAYERS):
    """
    Plays one dev-seed hand with a fresh seeded net in every seat.
    num_players: 3 to 8, which config the hand is.
    Returns (samples, trace) as self_play_hand gives them.
    """
    rng = random.Random(DEV_SEED)
    state = new_hand(num_players, rng)
    return self_play_hand(state, seeded_net(), EPSILON, rng)


def score_after_opening(net, opening_moves, seat):
    """
    Plays the dev-seed hand from the deal: opening_moves first, then the net's best move every turn.
    opening_moves: list of actions, in play order, whoever the seat. seat: int, whose score to give.
    Returns that seat's final score.
    """

    def opening_then_net(observation, actions, rng):
        num_played = len(observation.history)
        if num_played < len(opening_moves):
            return opening_moves[num_played]
        return actions[choose_action(net, encode_decision(observation, actions), 0.0, rng)]

    rng = random.Random(DEV_SEED)
    state = new_hand(NUM_PLAYERS, rng)
    _, hand_points = play_out(state, [opening_then_net] * NUM_PLAYERS, rng)
    return hand_points[seat]


class QueueFull(Exception):
    """Raised by StoppingQueue to end an actor_loop call, which never returns by itself."""


class StoppingQueue:
    """
    Stands in for the actors' sample queue in a test that runs actor_loop in this process.
    Keeps every item put on it in self.items, its hand unpacked, and raises QueueFull on the
    put that brings the count to max_items, after storing that item.
    """

    def __init__(self, max_items):
        self.max_items = max_items
        self.items = []

    def put(self, item):
        actor_id, hand_index, held_updates, packed_hand, extra_rows = item
        samples = unpack_hand(packed_hand)
        self.items.append((actor_id, hand_index, held_updates, samples, extra_rows))
        if len(self.items) == self.max_items:
            raise QueueFull


def samples_equal(first, second):
    """
    True when two lists of samples from self_play_hand hold the same decisions in the same
    order: equal state vectors, histories, history masks, taken actions and returns.
    """
    if len(first) != len(second):
        return False
    for first_sample, second_sample in zip(first, second):
        # The first four parts are numpy arrays; the last is the return, a float.
        for part_index in range(4):
            if not np.array_equal(first_sample[part_index], second_sample[part_index]):
                return False
        if first_sample[4] != second_sample[4]:
            return False
    return True


def returns_of(samples):
    """The return of each sample in a list of samples, in order: a list of floats."""
    returns = []
    for sample in samples:
        returns.append(sample[4])
    return returns


def recorded_train(monkeypatch, run_dir, shuffle_control):
    """
    Runs the smoke-sized train once with recorders in place of learner_step and around
    shuffle_returns, so a test sees what train handed each of them.
    run_dir: a path that does not exist yet. shuffle_control: train's flag.
    Returns (shuffle_calls, learner_batches, log_lines):
      shuffle_calls: one (samples handed in, samples returned) pair per call of shuffle_returns.
      learner_batches: the batch learner_step was handed at each update.
      log_lines: the run's log.jsonl, one dict per update.
    The recording learner_step updates nothing, so the net stays untrained; the batches and
    the log are what is under test.
    """
    shuffle_calls = []
    learner_batches = []

    def recording_shuffle(samples, rng):
        shuffled = shuffle_returns(samples, rng)
        shuffle_calls.append((samples, shuffled))
        return shuffled

    def recording_learner_step(q_net, optimizer, samples, **settings):
        learner_batches.append(samples)
        return 0.0, 0.0

    monkeypatch.setattr("stacker.dmc.shuffle_returns", recording_shuffle)
    monkeypatch.setattr("stacker.dmc.learner_step", recording_learner_step)
    run_dir.mkdir()
    train(
        DEV_SEED,
        SMOKE_ACTORS,
        run_dir,
        SMOKE_UPDATES,
        samples_per_update=SMOKE_SAMPLES_PER_UPDATE,
        checkpoint_every=SMOKE_UPDATES,
        shuffle_control=shuffle_control,
    )

    log_lines = []
    with open(run_dir / "log.jsonl") as log_file:
        for line in log_file:
            log_lines.append(json.loads(line))
    return shuffle_calls, learner_batches, log_lines


def control_optimizer(q_net):
    """The control RMSprop over q_net's parameters, with the settings train_one_process uses."""
    return torch.optim.RMSprop(
        q_net.parameters(),
        lr=LEARNING_RATE,
        alpha=RMSPROP_ALPHA,
        eps=RMSPROP_EPS,
        momentum=RMSPROP_MOMENTUM,
    )


def gradient_norm(q_net):
    """The length of q_net's stored gradients, all parameters taken as one long vector."""
    squared_sum = 0.0
    for parameter in q_net.parameters():
        squared_sum += float((parameter.grad**2).sum())
    return squared_sum**0.5


def test_forced_turn_skips_the_net():
    decision = decision_with_actions(1)
    rng = random.Random(DEV_SEED)
    state_before = rng.getstate()
    # Epsilon 0 never explores, so without the forced-turn rule the net would be called.
    index = choose_action(raising_net, decision, 0.0, rng)
    assert index == 0
    # A forced turn draws no random number: the rng is exactly where it was.
    assert rng.getstate() == state_before


def test_epsilon_zero_picks_the_highest_q():
    decision = decision_with_actions(PICK_NUM_ACTIONS)
    net = fixed_q_net(PICK_Q_VALUES)
    index = choose_action(net, decision, 0.0, random.Random(DEV_SEED))
    assert index == PICK_BEST_INDEX


def test_epsilon_one_picks_every_action_about_equally():
    decision = decision_with_actions(PICK_NUM_ACTIONS)
    rng = random.Random(DEV_SEED)
    counts = [0] * PICK_NUM_ACTIONS
    for _ in range(UNIFORM_DRAWS):
        # Epsilon 1 always explores, so the net must never be called.
        index = choose_action(raising_net, decision, 1.0, rng)
        counts[index] += 1
    for count in counts:
        assert UNIFORM_COUNT_LOW <= count <= UNIFORM_COUNT_HIGH


def test_scores_come_back_only_when_the_net_made_the_pick():
    decision = decision_with_actions(PICK_NUM_ACTIONS)
    net = fixed_q_net(PICK_Q_VALUES)
    index, q_values = choose_action_with_scores(net, decision, 0.0, random.Random(DEV_SEED))
    assert index == PICK_BEST_INDEX
    # The net gives float32 numbers, so they equal the constants only to float32 precision.
    assert q_values == pytest.approx(PICK_Q_VALUES)

    # Epsilon 1 always explores: a random move must not look like the net's own choice.
    _, exploring_scores = choose_action_with_scores(net, decision, 1.0, random.Random(DEV_SEED))
    assert exploring_scores is None


def test_only_late_and_close_choices_are_played_out():
    # Two legal moves: the net plays action 0, so action 1 is the only other move to try.
    close_scores = [GAP_JUST_CLOSE, 0.0]
    clear_scores = [GAP_JUST_CLEAR, 0.0]
    assert moves_to_play_out(close_scores, LAST_LATE_UNSEEN) == [1]
    assert moves_to_play_out(close_scores, FIRST_EARLY_UNSEEN) == []
    assert moves_to_play_out(clear_scores, LAST_LATE_UNSEEN) == []


def test_play_out_moves_are_the_second_and_third_best():
    # Out of order on purpose: best is action 2, then 3, then 0. The 3rd is far behind and still named.
    assert moves_to_play_out([0.60, 0.10, 1.20, 1.15], LAST_LATE_UNSEEN) == [3, 0]
    # The 2nd and 3rd are close to each other, but the best is far ahead: not a close choice.
    assert moves_to_play_out([0.85, 1.20, 0.90], LAST_LATE_UNSEEN) == []
    # On a tie the net plays the lowest index, so that one is left out.
    assert moves_to_play_out([1.0, 1.0, 1.0, 1.0], LAST_LATE_UNSEEN) == [1, 2]


def test_batched_picks_equal_choose_action():
    # catches: a padded slot winning the argmax (mask lost), an extra or missing rng draw (a
    # draw on a forced turn, the explore draw skipped), and answers put back at the wrong place.
    one_hand = real_decisions(NUM_PLAYERS)
    decisions = []
    for _ in range(BATCHED_POOL_COPIES):
        decisions.extend(one_hand)
    action_counts = set()
    for decision in decisions:
        action_counts.add(len(decision[3]))
    # Forced turns and more than one K with a choice: otherwise a branch goes untested.
    assert 1 in action_counts
    assert len(action_counts) > 2

    net = seeded_net()
    with torch.no_grad():
        net.mlp[-1].bias.fill_(NEGATIVE_BIAS)

    # Two identical sets of rngs: one for the batched call, one for choose_action.
    batched_rngs = []
    alone_rngs = []
    for position in range(len(decisions)):
        name = f"batched-pick:{position // DECISIONS_PER_RNG}"
        if position % DECISIONS_PER_RNG == 0:
            batched_rngs.append(random.Random(name))
            alone_rngs.append(random.Random(name))
        else:
            batched_rngs.append(batched_rngs[-1])
            alone_rngs.append(alone_rngs[-1])

    batched = choose_actions_batched(
        net, decisions, BATCHED_EPSILON, batched_rngs, torch.device("cpu")
    )
    alone = []
    for position in range(len(decisions)):
        alone.append(
            choose_action(net, decisions[position], BATCHED_EPSILON, alone_rngs[position])
        )

    assert batched == alone
    # Each rng ends where choose_action leaves it: the hand's next draws are unchanged.
    for position in range(len(decisions)):
        assert batched_rngs[position].getstate() == alone_rngs[position].getstate()


@needs_cuda
def test_lockstep_hands_on_gpu_equal_cpu_hands():
    # catches: the GPU's float math flipping a near-tie argmax, so a fast actor's hand on the
    # GPU is no longer the hand self_play_hand plays on the CPU from the same stream.
    cpu_net = seeded_net()
    gpu_net = seeded_net().to("cuda")
    slots = []
    for hand_index in range(LOCKSTEP_HANDS):
        rng = random.Random(hand_stream_name(LOCKSTEP_SEED, LOCKSTEP_ACTOR, hand_index))
        slots.append(HandSlot(hand_index, rng, new_hand(NUM_PLAYERS, rng)))

    gpu_traces = {}
    while len(gpu_traces) < LOCKSTEP_HANDS:
        finished = advance_slots(
            slots, gpu_net, BATCHED_EPSILON, HISTORY_WINDOW, torch.device("cuda")
        )
        for slot, _ in finished:
            gpu_traces[slot.hand_index] = slot.trace

    for hand_index in range(LOCKSTEP_HANDS):
        rng = random.Random(hand_stream_name(LOCKSTEP_SEED, LOCKSTEP_ACTOR, hand_index))
        _, cpu_trace = self_play_hand(new_hand(NUM_PLAYERS, rng), cpu_net, BATCHED_EPSILON, rng)
        assert gpu_traces[hand_index] == cpu_trace


def test_lockstep_hands_equal_self_play_hand():
    # catches: one hand's records landing in another (cross-talk), a decision given the wrong
    # seat's score, decisions out of order, and a hand that never finishes or finishes twice.
    net = seeded_net()
    device = torch.device("cpu")
    slots = []
    for hand_index in range(LOCKSTEP_HANDS):
        rng = random.Random(hand_stream_name(LOCKSTEP_SEED, LOCKSTEP_ACTOR, hand_index))
        slots.append(HandSlot(hand_index, rng, new_hand(NUM_PLAYERS, rng)))

    # Passes until every hand is over; each finished hand is kept by its hand index.
    finished_by_hand = {}
    while len(finished_by_hand) < LOCKSTEP_HANDS:
        finished = advance_slots(slots, net, BATCHED_EPSILON, HISTORY_WINDOW, device)
        # A pass with every hand already over would loop forever: some hand must be in play.
        assert len(finished) > 0 or any_in_play(slots)
        for slot, samples in finished:
            assert slot.hand_index not in finished_by_hand
            finished_by_hand[slot.hand_index] = (slot.trace, samples)

    for hand_index in range(LOCKSTEP_HANDS):
        rng = random.Random(hand_stream_name(LOCKSTEP_SEED, LOCKSTEP_ACTOR, hand_index))
        expected_samples, expected_trace = self_play_hand(
            new_hand(NUM_PLAYERS, rng), net, BATCHED_EPSILON, rng
        )
        trace, samples = finished_by_hand[hand_index]
        assert trace == expected_trace
        assert len(samples) == len(expected_samples)
        for sample, expected in zip(samples, expected_samples):
            # The four arrays exactly equal, then the return.
            for part in range(4):
                assert np.array_equal(sample[part], expected[part])
            assert sample[4] == expected[4]


def any_in_play(slots):
    """True if some slot's hand still has a seat to act."""
    for slot in slots:
        if slot.state.turn is not None:
            return True
    return False


@pytest.mark.parametrize("mixed_configs", [False, True])
def test_fast_actor_plays_its_own_streams(mixed_configs):
    # catches: a hand index reused when a slot refills, two actors playing the same deal (the
    # actor id missing from the stream), an actor scoring with weights other than the shared
    # net's, and the queue item packed in the wrong order.
    # catches (mixed): a hand dealt as another config than actor_loop deals for the same seed, in
    # the first slots or on a refill.
    net = seeded_net()
    context = torch.multiprocessing.get_context("spawn")
    device_names = []
    for _ in range(FAST_GATE_ACTORS):
        device_names.append("cpu")
    shared_nets, version = make_shared_nets(context, device_names, net)
    sample_queue = context.Queue()

    actors = []
    for actor_id in range(FAST_GATE_ACTORS):
        actor = context.Process(
            target=fast_actor_loop,
            args=(
                actor_id,
                LOCKSTEP_SEED,
                "cpu",
                shared_nets[actor_id],
                version,
                sample_queue,
                BATCHED_EPSILON,
                HISTORY_WINDOW,
                FAST_GATE_HANDS,
                mixed_configs,
            ),
            daemon=True,
        )
        actor.start()
        actors.append(actor)
    items = []
    try:
        for _ in range(FAST_GATE_ITEMS):
            queued_item = sample_queue.get(timeout=FAST_GATE_TIMEOUT_SECONDS)
            sent_actor_id, hand_index, held_updates, packed_hand, extra_rows = queued_item
            samples = unpack_hand(packed_hand)
            items.append((sent_actor_id, hand_index, held_updates, samples, extra_rows))
    finally:
        for actor in actors:
            actor.terminate()
        for actor in actors:
            actor.join()

    seen = set()
    actors_seen = set()
    configs_seen = set()
    for actor_id, hand_index, held_updates, samples, num_extra_rows in items:
        assert (actor_id, hand_index) not in seen
        seen.add((actor_id, hand_index))
        actors_seen.add(actor_id)
        # No learner ran, so the version stayed 0 and the first refresh took update 0.
        assert held_updates == 0
        # The fast actor makes no ExIt rows.
        assert num_extra_rows == 0
        rng = random.Random(hand_stream_name(LOCKSTEP_SEED, actor_id, hand_index))
        num_players = NUM_PLAYERS
        if mixed_configs:
            num_players = draw_num_players(LOCKSTEP_SEED, actor_id, hand_index)
        configs_seen.add(num_players)
        expected, _ = self_play_hand(new_hand(num_players, rng), net, BATCHED_EPSILON, rng)
        assert samples_equal(samples, expected)
    assert actors_seen == set(range(FAST_GATE_ACTORS))
    # The mixed case proves nothing if every hand drawn happened to be 4p1d.
    if mixed_configs:
        assert len(configs_seen) > 1


def test_fast_actor_run_learns_from_fresh_weights(tmp_path):
    # catches: the actors' refresh skipped or write_weights never called (held_updates stays 0,
    # so the lag on the last update is the whole run), an actor given a net index past the
    # shared nets, and a checkpoint saved from weights older than the learner's.
    q_net, actor_net = train(
        DEV_SEED,
        SMOKE_ACTORS,
        tmp_path,
        FAST_RUN_UPDATES,
        samples_per_update=SMOKE_SAMPLES_PER_UPDATE,
        checkpoint_every=FAST_RUN_UPDATES,
        fast_actor=True,
        actor_hands=FAST_GATE_HANDS,
        actor_devices=("cpu", "cpu"),
    )

    log_lines = []
    with open(tmp_path / "log.jsonl") as log_file:
        for line in log_file:
            log_lines.append(json.loads(line))
    assert len(log_lines) == FAST_RUN_UPDATES
    for log_line in log_lines:
        assert math.isfinite(log_line["loss"])
        # A hand cannot hold weights newer than the learner's.
        assert log_line["actor_lag_max"] >= 0

    # Before the last update the learner had made FAST_RUN_UPDATES - 1 updates; an actor that
    # never took new weights would lag by exactly that on every hand.
    assert log_lines[-1]["actor_lag_mean"] < FAST_RUN_UPDATES - 1

    # The last checkpoint holds the learner's final weights.
    checkpoint = torch.load(tmp_path / f"checkpoint_{FAST_RUN_UPDATES:06d}.pt")
    learner_weights = q_net.state_dict()
    for name in learner_weights:
        assert torch.equal(checkpoint[name], learner_weights[name].cpu())


def test_scripted_hand_gives_each_decision_its_own_seats_score():
    hands = []
    for hand_text in SCRIPTED_HANDS:
        hands.append(parse_cards(hand_text))
    state = HandState(hands, 1, 0, None, [])

    # Every turn is forced, so the net is never needed and epsilon does not matter.
    samples, trace = self_play_hand(state, raising_net, EPSILON, random.Random(DEV_SEED))

    seats = []
    for seat, _ in trace:
        seats.append(seat)
    assert tuple(seats) == SCRIPTED_SEATS

    returns = []
    for sample in samples:
        returns.append(sample[4])
    # Seat 1 decides twice (a pass, then its last card): both decisions get its 1 point.
    assert tuple(returns) == SCRIPTED_RETURNS


def test_samples_match_the_hand_that_was_played():
    samples, trace = dealt_hand_samples()

    # One sample per decision, forced turns included.
    assert len(samples) == len(trace)

    # The return each seat's decisions carry, filled in as the samples are walked.
    returns_by_seat = {}
    for (seat, action), sample in zip(trace, samples):
        state_vector, history, history_mask, taken_action, hand_return = sample

        # Decode: the one stored action row is the encoding of the action in the trace.
        assert taken_action.shape == (1, ACTION_DIM)
        assert np.array_equal(taken_action[0], encode_action(action))

        # Every decision of one seat carries the same return.
        if seat in returns_by_seat:
            assert hand_return == returns_by_seat[seat]
        returns_by_seat[seat] = hand_return

    # Across the four seats the returns are one 2, one 1 and two 0s.
    assert sorted(returns_by_seat.values()) == [0.0, 0.0, 1.0, 2.0]
    # The hand ends on the play that puts the second seat out, so the last decider scored 1.
    last_seat = trace[-1][0]
    assert returns_by_seat[last_seat] == 1.0


@pytest.mark.parametrize("num_players", list(CONFIGS))
def test_every_move_carries_its_own_seats_score_in_every_config(num_players):
    # catches: scores given to the wrong seat at a table size other than 4.
    samples, trace = dealt_hand_samples(num_players)

    # Who went out first and second is worked out here by counting cards, not read from the game.
    cards_left = [CONFIGS[num_players].hand_size] * num_players
    expected_scores = [0.0] * num_players
    scores_to_give = [2.0, 1.0]
    for seat, action in trace:
        if action != PASS:
            cards_left[seat] -= len(action.cards)
            if cards_left[seat] == 0:
                expected_scores[seat] = scores_to_give.pop(0)
    assert scores_to_give == []

    assert len(samples) == len(trace)
    for (seat, _), sample in zip(trace, samples):
        assert sample[4] == expected_scores[seat]


def test_extra_rows_leave_the_real_hand_unchanged(monkeypatch):
    # Every close late choice is played out, so any trace a play-out leaves on the hand shows.
    monkeypatch.setattr("stacker.dmc.EXIT_PLAY_OUT_CHANCE", 1.0)
    net = seeded_net()
    plain_rng = random.Random(DEV_SEED)
    plain_samples, plain_trace = self_play_hand(
        new_hand(NUM_PLAYERS, plain_rng), net, BATCHED_EPSILON, plain_rng
    )
    exit_hand_rng = random.Random(DEV_SEED)
    exit_samples, exit_trace = self_play_hand(
        new_hand(NUM_PLAYERS, exit_hand_rng), net, BATCHED_EPSILON, exit_hand_rng,
        exit_rng=random.Random(EXIT_STREAM),
    )

    assert exit_trace == plain_trace
    assert exit_hand_rng.getstate() == plain_rng.getstate()
    # The hand's own samples come first, the extra ones after them.
    assert len(exit_samples) > len(plain_samples)
    for plain_sample, exit_sample in zip(plain_samples, exit_samples):
        for plain_part, exit_part in zip(plain_sample, exit_sample):
            assert np.array_equal(plain_part, exit_part)


def test_extra_rows_match_the_hand_played_again(monkeypatch):
    monkeypatch.setattr("stacker.dmc.EXIT_PLAY_OUT_CHANCE", 1.0)
    net = seeded_net()
    # Epsilon 0: the net's play has no luck in it, so a second play-through must give the same score.
    rng = random.Random(DEV_SEED)
    samples, trace = self_play_hand(
        new_hand(NUM_PLAYERS, rng), net, 0.0, rng, exit_rng=random.Random(EXIT_STREAM)
    )
    extra_samples = samples[len(trace) :]

    # Walk the real hand again and, at each choice the rule names, play the whole hand from the deal:
    # the real moves up to there, the tried move, then the net.
    rng = random.Random(DEV_SEED)
    state = new_hand(NUM_PLAYERS, rng)
    num_checked = 0
    for turn_index in range(len(trace)):
        seat, played_action = trace[turn_index]
        observation = observe(state, trace[:turn_index])
        actions = legal_actions(state)
        decision = encode_decision(observation, actions)
        _, q_values = choose_action_with_scores(net, decision, 0.0, rng)
        other_moves = []
        if q_values is not None:
            other_moves = moves_to_play_out(q_values, len(unseen_cards(observation)))
        for move_index in other_moves:
            opening_moves = []
            for _, action in trace[:turn_index]:
                opening_moves.append(action)
            opening_moves.append(actions[move_index])
            expected_score = score_after_opening(net, opening_moves, seat)

            state_vector, history, history_mask, tried_action, score = extra_samples[num_checked]
            assert np.array_equal(state_vector, samples[turn_index][0])
            assert np.array_equal(history, samples[turn_index][1])
            assert np.array_equal(history_mask, samples[turn_index][2])
            assert tried_action.shape == (1, ACTION_DIM)
            assert np.array_equal(tried_action[0], encode_action(actions[move_index]))
            assert score == expected_score
            num_checked += 1
        apply_action(state, played_action)

    # Nothing else was stored, such as the moves after the tried one.
    assert num_checked == len(extra_samples)
    assert num_checked > 0


def plain_and_match_nets():
    """A plain net, and a match net loaded from it that picks moves by its points output alone."""
    plain_net = seeded_net()
    match_net = QNet(head=HEAD_MATCH, match_blend=POINTS_ONLY_BLEND)
    load_plain_weights(match_net, plain_net)
    return plain_net, match_net


def test_match_net_self_play_samples_hold_each_seats_scores_and_targets():
    # catches: the scores left out of the samples or put in the wrong place, a seat given another
    # seat's view of them, a move that differs from the plain net's, or a sample given another
    # seat's targets, or targets for a hand played at 0-0-0-0.
    plain_net, match_net = plain_and_match_nets()

    # The same deal and random numbers for both nets, with a match under way for the match net.
    plain_rng = random.Random(DEV_SEED)
    plain_state = new_hand(NUM_PLAYERS, plain_rng)
    plain_samples, plain_trace = self_play_hand(plain_state, plain_net, EPSILON, plain_rng)
    match_rng = random.Random(DEV_SEED)
    match_state = new_hand(NUM_PLAYERS, match_rng)
    match_state.match_scores = list(UNEVEN_MATCH_SCORES)
    match_samples, match_trace = self_play_hand(match_state, match_net, EPSILON, match_rng)
    assert match_trace == plain_trace

    # The moves alone cannot show a wrong score: the score weights are still zero. So the score
    # cells of every sample are checked against cells worked out here.
    for index in range(len(match_samples)):
        state_vector = match_samples[index][0]
        assert np.array_equal(state_vector[:STATE_DIM], plain_samples[index][0])
        # Row k is the seat k places after the one that decided, with its score's cell lit.
        seat = match_trace[index][0]
        expected_scores = np.zeros(MATCH_SCORES_DIM)
        for places_after in range(NUM_PLAYERS):
            score = UNEVEN_MATCH_SCORES[(seat + places_after) % NUM_PLAYERS]
            expected_scores[places_after * MATCH_SCORE_BITS + score] = 1.0
        assert np.array_equal(state_vector[STATE_DIM:], expected_scores)

    # The plain net's return is the seat's points, so together they give the hand's points per seat.
    hand_points = [0] * NUM_PLAYERS
    for index in range(len(plain_samples)):
        hand_points[plain_trace[index][0]] = int(plain_samples[index][4])
    win_table = match_win_table()
    elo_table = match_elo_table(win_table)
    expected_targets = match_targets(UNEVEN_MATCH_SCORES, hand_points, win_table, elo_table)
    for index in range(len(match_samples)):
        assert match_samples[index][4] == expected_targets[match_trace[index][0]]


def test_saved_match_net_plays_and_scores_like_the_plain_net(tmp_path):
    # catches: a blend not read from the run's config, or the scores missing when a saved net plays
    # or when net_q_values reads its values.
    plain_net, match_net = plain_and_match_nets()
    checkpoint_path = tmp_path / "checkpoint_000000.pt"
    torch.save(match_net.state_dict(), checkpoint_path)
    config = dict(CONTROL_NET_CONFIG)
    config["head"] = HEAD_MATCH
    config["match_blend"] = list(POINTS_ONLY_BLEND)
    loaded_net, window = load_checkpoint_net(checkpoint_path, config)

    # Each net plays all four seats of the same deal, in the middle of a match.
    traces = []
    for net in (plain_net, loaded_net):
        rng = random.Random(DEV_SEED)
        state = new_hand(NUM_PLAYERS, rng)
        state.match_scores = list(UNEVEN_MATCH_SCORES)
        agent = functools.partial(checkpoint_agent, net, window)
        trace, _ = play_out(state, [agent] * NUM_PLAYERS, rng)
        traces.append(trace)
    assert traces[0] == traces[1]

    # The first turn of that deal, read through net_q_values.
    state = new_hand(NUM_PLAYERS, random.Random(DEV_SEED))
    state.match_scores = list(UNEVEN_MATCH_SCORES)
    observation = observe(state, [])
    actions = legal_actions(state)
    plain_values = net_q_values(plain_net, window, observation, actions)
    match_values = net_q_values(loaded_net, window, observation, actions)
    assert match_values == pytest.approx(plain_values, abs=MATCH_Q_TOLERANCE)


def test_collate_samples_shapes():
    samples, _ = dealt_hand_samples()
    batch_size = len(samples)
    net_inputs, taken_index, returns = collate_samples(samples)
    state, history, history_mask, actions, action_mask = net_inputs

    assert state.shape == (batch_size, STATE_DIM)
    assert history.shape == (batch_size, HISTORY_WINDOW, MOVE_DIM)
    assert history_mask.shape == (batch_size, HISTORY_WINDOW)
    # K = 1: one action row per sample, none of it padding.
    assert actions.shape == (batch_size, 1, ACTION_DIM)
    assert action_mask.shape == (batch_size, 1)
    assert bool(action_mask.all())

    assert taken_index.shape == (batch_size,)
    assert taken_index.dtype == torch.int64
    assert bool((taken_index == 0).all())

    # One axis: a [B, 1] here would broadcast to [B, B] inside the loss.
    assert returns.shape == (batch_size,)
    assert returns.dtype == torch.float32
    for row, sample in enumerate(samples):
        assert np.array_equal(actions[row, 0].numpy(), sample[3][0])
        assert float(returns[row]) == sample[4]


def test_loss_falls_on_a_fixed_batch():
    samples, _ = dealt_hand_samples()
    net = seeded_net()
    optimizer = control_optimizer(net)
    losses = []
    for _ in range(FIXED_BATCH_UPDATES):
        loss, _ = learner_step(net, optimizer, samples)
        losses.append(loss)
    assert losses[-1] < FIXED_BATCH_LOSS_FRACTION * losses[0]


def match_net_errors(match_net, samples):
    """The mean squared error of each output, (points, Elo, win), at the actions samples played."""
    net_inputs, _, targets = collate_samples(samples)
    state, history, history_mask, actions, _ = net_inputs
    with torch.no_grad():
        outputs = match_net.head_outputs(state, history, history_mask, actions)  # [B, 1, 3]
    return ((outputs[:, 0] - targets) ** 2).mean(dim=0).tolist()


def test_every_match_output_learns_on_a_fixed_hand():
    # catches: an output cut off from learning, learner_step using another head's loss for a match
    # net, or win's loss weight not handed on.
    # A fresh net, not one loaded from a plain net. There the three outputs start as copies, so the
    # layers they share would carry a cut-off output along with the other two.
    torch.manual_seed(DEV_SEED)
    match_net = QNet(head=HEAD_MATCH, match_blend=POINTS_ONLY_BLEND)
    # A match's first hand, 0-0-0-0: all three targets differ about as much between the seats. At
    # uneven scores win's can be nearly the same for every seat, which leaves little to learn.
    rng = random.Random(DEV_SEED)
    samples, _ = self_play_hand(new_hand(NUM_PLAYERS, rng), match_net, EPSILON, rng)
    start_errors = match_net_errors(match_net, samples)

    optimizer = control_optimizer(match_net)
    losses = []
    for _ in range(FIXED_BATCH_UPDATES):
        loss, _ = learner_step(match_net, optimizer, samples, win_loss_weight=TEST_WIN_LOSS_WEIGHT)
        losses.append(loss)

    # The first loss is measured before any update, so it is the three starting errors added.
    points_error, elo_error, win_error = start_errors
    expected_loss = points_error + elo_error + TEST_WIN_LOSS_WEIGHT * win_error
    assert losses[0] == pytest.approx(expected_loss, rel=1e-5)

    # Each output is checked alone: a sum can fall while one of the three stays where it was.
    end_errors = match_net_errors(match_net, samples)
    for start_error, end_error in zip(start_errors, end_errors):
        assert end_error < FIXED_BATCH_LOSS_FRACTION * start_error


def test_untrained_classifier_loss_is_ln3():
    # catches: the learner training a classifier net's Q with the squared error (about 0.6 here)
    # instead of the cross-entropy on its logits, or a sum where the mean belongs.
    samples, _ = dealt_hand_samples()
    torch.manual_seed(DEV_SEED)
    net = QNet(head=HEAD_CLASSIFIER)
    loss, _ = learner_step(net, control_optimizer(net), samples)
    # Untrained logits are near 0, so every class gets about 1/3 and the loss is about ln 3,
    # whatever the labels.
    assert abs(loss - math.log(3)) < CLASSIFIER_INITIAL_LOSS_TOLERANCE


def test_one_step_moves_every_parameter():
    samples, _ = dealt_hand_samples()
    net = seeded_net()
    before = []
    for parameter in net.parameters():
        before.append(parameter.detach().clone())

    learner_step(net, control_optimizer(net), samples)

    for (name, parameter), old_value in zip(net.named_parameters(), before):
        assert not torch.equal(parameter, old_value), name


def dealt_large_return_samples():
    """The dealt hand's samples with returns scaled up, so their gradient is longer than the cap."""
    samples, _ = dealt_hand_samples()
    large_samples = []
    for state_vector, history, history_mask, taken_action, hand_return in samples:
        scaled_return = hand_return * LARGE_RETURN_SCALE
        large_samples.append((state_vector, history, history_mask, taken_action, scaled_return))
    return large_samples


def test_large_gradient_is_clipped_to_the_cap():
    large_samples = dealt_large_return_samples()
    net = seeded_net()
    _, norm_before_clip = learner_step(net, control_optimizer(net), large_samples)

    # The batch really did need clipping, and what is left on the weights is exactly the cap.
    assert norm_before_clip > MAX_GRAD_NORM
    assert gradient_norm(net) == pytest.approx(MAX_GRAD_NORM, abs=CLIP_TOLERANCE)


def test_the_cap_a_run_names_is_the_one_used():
    # catches: the clip length accepted and dropped, so a transformer clips at the MLP's 40.
    net = seeded_net()
    learner_step(
        net, control_optimizer(net), dealt_large_return_samples(), max_grad_norm=TEST_GRAD_CAP
    )
    assert gradient_norm(net) == pytest.approx(TEST_GRAD_CAP, abs=CLIP_TOLERANCE)


def test_old_gradients_are_cleared_before_an_update():
    samples, _ = dealt_hand_samples()

    # The reference: one update on a net with no gradients stored yet.
    clean_net = seeded_net()
    _, clean_norm = learner_step(clean_net, control_optimizer(clean_net), samples)

    # The same weights, but with a gradient already stored on every one of them, as an earlier
    # update leaves behind. backward() adds to what is stored, so if learner_step did not
    # clear it first, the gradient it measures would be this batch's plus the leftover.
    stale_net = seeded_net()
    for parameter in stale_net.parameters():
        parameter.grad = torch.full_like(parameter, STALE_GRADIENT_VALUE)
    _, stale_norm = learner_step(stale_net, control_optimizer(stale_net), samples)

    # Same weights and same batch, so the same gradient: the leftover had no effect.
    assert stale_norm == pytest.approx(clean_norm, rel=STALE_GRADIENT_TOLERANCE)


def test_a_batch_in_parts_makes_the_same_update_as_the_whole_batch():
    # catches: the parts averaged as if they were equal in size, gradients cleared or clipped
    # part by part, a part left out, the wrong loss reported, and backward() called only after the
    # last part, which gives the right gradient but saves no memory; and returns left behind when
    # the samples are sorted by length.
    # Hands of every config in a random order, so sorting moves the samples. Large returns, so
    # clipping changes the gradient and clipping at the wrong moment shows.
    samples = []
    for num_players in CONFIGS:
        hand_rng = random.Random(DEV_SEED)
        hand_samples, _ = self_play_hand(
            new_hand(num_players, hand_rng), seeded_net(), EPSILON, hand_rng
        )
        for *arrays, hand_return in hand_samples:
            samples.append((*arrays, hand_return * LARGE_RETURN_SCALE))
    random.Random(DEV_SEED).shuffle(samples)
    # The last part gets one sample: the most uneven split there is.
    samples_per_backward = (len(samples) - 1) // FULL_PARTS
    samples = samples[:samples_per_backward * FULL_PARTS + 1]

    whole_net = seeded_net()
    whole_loss, whole_norm = learner_step(whole_net, control_optimizer(whole_net), samples)

    # Notes each pass through the net and each pass back, in the order they happen.
    passes = []

    def note_forward(net, inputs, q_values):
        passes.append(("forward", len(q_values)))
        q_values.register_hook(note_backward)

    def note_backward(gradient):
        passes.append(("backward", len(gradient)))

    parts_net = seeded_net()
    parts_net.register_forward_hook(note_forward)
    parts_loss, parts_norm = learner_step(
        parts_net, control_optimizer(parts_net), samples, samples_per_backward=samples_per_backward
    )

    # Every part's backward() comes right after its own forward pass.
    expected_passes = []
    for part_size in [samples_per_backward] * FULL_PARTS + [1]:
        expected_passes.append(("forward", part_size))
        expected_passes.append(("backward", part_size))
    assert passes == expected_passes

    assert whole_norm > MAX_GRAD_NORM
    assert parts_loss == pytest.approx(whole_loss, rel=PARTS_TOLERANCE)
    assert parts_norm == pytest.approx(whole_norm, rel=PARTS_TOLERANCE)
    # learner_step leaves the update's gradients on the weights, so they can be compared directly.
    for (name, parts_weight), whole_weight in zip(
        parts_net.named_parameters(), whole_net.parameters()
    ):
        gap = (parts_weight.grad - whole_weight.grad).norm()
        assert gap <= PARTS_TOLERANCE * MAX_GRAD_NORM, name


def test_a_packed_hand_comes_back_the_same():
    # catches: samples or arrays in another order, bits lost at the end of the last byte, another
    # number type, a return of the wrong sample; and a number that a bit cannot hold rounded away.
    samples, _ = dealt_hand_samples()
    returned_samples = unpack_hand(pickle.loads(pickle.dumps(pack_hand(samples))))
    assert len(returned_samples) == len(samples)
    for returned_sample, sample in zip(returned_samples, samples):
        *returned_arrays, returned_score = returned_sample
        *arrays, score = sample
        assert returned_score == score
        for returned_array, array in zip(returned_arrays, arrays):
            assert returned_array.dtype == array.dtype
            assert np.array_equal(returned_array, array)

    state_vector, history, history_mask, taken_action, score = samples[0]
    half_sample = (state_vector * 0.5, history, history_mask, taken_action, score)
    with pytest.raises(ValueError, match="not 0 or 1"):
        pack_hand([half_sample])


def test_write_weights_copies_the_weights():
    # catches: the version raised with no weights copied, so fast actors play on the first net.
    context = torch.multiprocessing.get_context("spawn")
    shared_nets, version = make_shared_nets(context, ["cpu"], seeded_net())
    torch.manual_seed(DEV_SEED + 1)
    learner_net = QNet()
    write_weights(learner_net, shared_nets, version)
    for shared_weights, learner_weights in zip(
        shared_nets[0].parameters(), learner_net.parameters()
    ):
        assert torch.equal(shared_weights, learner_weights)


def test_parts_hold_decisions_of_one_length():
    # catches: parts that mix table sizes or history lengths, which pads short decisions to the
    # longest and costs the transformer about a fifth of its training time.
    samples = []
    for num_players in CONFIGS:
        hand_rng = random.Random(DEV_SEED)
        hand_samples, _ = self_play_hand(
            new_hand(num_players, hand_rng), seeded_net(), EPSILON, hand_rng
        )
        samples.extend(hand_samples[:TEST_PART_SIZE])
    random.Random(DEV_SEED).shuffle(samples)

    lengths_by_part = []

    def note_lengths(net, inputs):
        state, _, history_mask, _, _ = inputs
        players = state[:, STATE_PLAYERS].argmax(dim=1).tolist()
        lengths_by_part.append(list(zip(players, history_mask.sum(dim=1).tolist())))

    net = seeded_net()
    net.register_forward_pre_hook(note_lengths)
    learner_step(net, control_optimizer(net), samples, samples_per_backward=TEST_PART_SIZE)

    # As many samples of each config as fit one part, so each part is one config, shortest first.
    assert len(lengths_by_part) == len(CONFIGS)
    for config_place, lengths in enumerate(lengths_by_part):
        expected = []
        for moves_before in range(TEST_PART_SIZE):
            expected.append((config_place, moves_before))
        assert lengths == expected


def test_optimizer_is_built_as_named():
    net = seeded_net()
    # The settings are written out here, not imported, so a changed constant fails the gate.
    rmsprop = build_optimizer(net, "rmsprop", ARM_LEARNING_RATE)
    assert type(rmsprop) is torch.optim.RMSprop
    settings = rmsprop.param_groups[0]
    assert settings["lr"] == ARM_LEARNING_RATE
    assert settings["alpha"] == 0.99
    assert settings["eps"] == 1e-5
    assert settings["momentum"] == 0.0
    assert settings["weight_decay"] == 0.0

    adam = build_optimizer(net, "adam", ARM_LEARNING_RATE)
    assert type(adam) is torch.optim.Adam
    settings = adam.param_groups[0]
    assert settings["lr"] == ARM_LEARNING_RATE
    assert settings["betas"] == (0.9, 0.999)
    assert settings["eps"] == 1e-8
    assert settings["weight_decay"] == 0.0

    # A name that is not one of the three must stop the run, not train the control.
    with pytest.raises(ValueError):
        build_optimizer(net, "sgd", ARM_LEARNING_RATE)
    # Plain Adam would mix the decay into the gradient, which is another method than AdamW.
    with pytest.raises(ValueError):
        build_optimizer(net, "adam", ARM_LEARNING_RATE, TEST_WEIGHT_DECAY)


def test_adamw_shrinks_the_weight_matrices_and_nothing_else():
    # catches: no weight decay at all; decay on the biases, the norm gains, the CLS vector or the
    # on-table vector; an embedding table left out; Adam's other settings changed.
    net, _ = build_net(transformer_config())
    adamw = build_optimizer(net, "adamw", ARM_LEARNING_RATE, TEST_WEIGHT_DECAY)
    assert type(adamw) is torch.optim.AdamW
    for settings in adamw.param_groups:
        assert settings["lr"] == ARM_LEARNING_RATE
        assert settings["betas"] == (0.9, 0.999)
        assert settings["eps"] == 1e-8

    weights_before = {}
    for name, parameter in net.named_parameters():
        weights_before[name] = parameter.detach().clone()
        # With a gradient of zero, Adam's own step is zero, so only the decay can move a weight.
        parameter.grad = torch.zeros_like(parameter)
    adamw.step()

    not_decayed_vectors = ("token_builder.summary_vector", "token_builder.on_table_vector")
    for name, parameter in net.named_parameters():
        if name.endswith("bias") or "norm" in name or name in not_decayed_vectors:
            expected = weights_before[name]
        else:
            expected = weights_before[name] * (1 - ARM_LEARNING_RATE * TEST_WEIGHT_DECAY)
        assert torch.allclose(parameter, expected, rtol=1e-6, atol=0.0), name


def test_shuffle_moves_only_the_returns():
    samples, _trace = dealt_hand_samples()
    returns_before = []
    for sample in samples:
        returns_before.append(sample[4])

    shuffled = shuffle_returns(samples, random.Random(SHUFFLE_STREAM))

    # The input list is not changed: train still holds the real batch if it wants it.
    returns_after_call = []
    for sample in samples:
        returns_after_call.append(sample[4])
    assert returns_after_call == returns_before

    # State, history, history mask and taken action stay where they were. `is` compares the
    # objects themselves, so a copy with equal numbers would not pass either.
    assert len(shuffled) == len(samples)
    for sample, shuffled_sample in zip(samples, shuffled):
        for part_index in range(4):
            assert shuffled_sample[part_index] is sample[part_index]

    # The returns are the same numbers, each as often as before, in another order. So the
    # batch's mean and variance are untouched and only the pairing with decisions is broken.
    shuffled_returns = []
    for shuffled_sample in shuffled:
        shuffled_returns.append(shuffled_sample[4])
    assert sorted(shuffled_returns) == sorted(returns_before)
    assert shuffled_returns != returns_before

    # The order comes from the rng alone: the same stream name gives the same order.
    again = shuffle_returns(samples, random.Random(SHUFFLE_STREAM))
    again_returns = []
    for again_sample in again:
        again_returns.append(again_sample[4])
    assert again_returns == shuffled_returns


@pytest.mark.parametrize("head", ["mse", HEAD_CLASSIFIER])
def test_same_seed_gives_identical_results(head):
    # catches (classifier): a classifier path that draws from an unseeded stream.
    first = train_one_process(DEV_SEED, LOOP_UPDATES, LOOP_SAMPLES_PER_UPDATE, head=head)
    second = train_one_process(DEV_SEED, LOOP_UPDATES, LOOP_SAMPLES_PER_UPDATE, head=head)
    other_seed = train_one_process(DEV_SEED + 1, LOOP_UPDATES, LOOP_SAMPLES_PER_UPDATE, head=head)

    assert len(first) == LOOP_UPDATES
    assert first == second
    # The seed is really used: another one gives other weights and other hands.
    assert first != other_seed


def test_one_process_loop_trains_on_each_sample_once(monkeypatch):
    # Stands in for learner_step inside train_one_process: keeps each batch it is handed and
    # updates nothing. The loop's own code, which cuts the batches, is what is under test.
    batches = []

    def recording_learner_step(q_net, optimizer, samples):
        batches.append(samples)
        return 0.0, 0.0

    monkeypatch.setattr("stacker.dmc.learner_step", recording_learner_step)
    train_one_process(DEV_SEED, LOOP_UPDATES, LOOP_SAMPLES_PER_UPDATE)

    assert len(batches) == LOOP_UPDATES
    # id() is the identity of the sample object itself, so a sample handed over in two batches
    # shows up as a repeated id. Every batch is still held in `batches`, so no id is reused
    # for a new object.
    sample_ids = set()
    for batch in batches:
        assert len(batch) == LOOP_SAMPLES_PER_UPDATE
        for sample in batch:
            assert id(sample) not in sample_ids
            sample_ids.add(id(sample))


def test_stream_name_uses_seed_actor_and_hand():
    name = hand_stream_name(DEV_SEED, STREAM_ACTOR, STREAM_HAND)
    # Each input alone changes the name: another run, another actor, another hand.
    assert hand_stream_name(DEV_SEED + 1, STREAM_ACTOR, STREAM_HAND) != name
    assert hand_stream_name(DEV_SEED, STREAM_ACTOR + 1, STREAM_HAND) != name
    assert hand_stream_name(DEV_SEED, STREAM_ACTOR, STREAM_HAND + 1) != name
    # And the name is a fixed function of them: the same hand is dealt on a rerun.
    assert hand_stream_name(DEV_SEED, STREAM_ACTOR, STREAM_HAND) == name


def test_config_draw_gives_each_config_about_equal_samples():
    # catches: configs picked equally often (8p2d would get 26% of the samples, 3p1d 8%), and
    # weights turned upside down.
    num_hands = 20_000
    # The rarest config is picked about 1,800 times, so luck moves its share by about 2%.
    tolerance = 0.10

    # A hand's expected samples are its config's average moves.
    samples_by_config = {}
    for num_players in MOVES_PER_HAND:
        samples_by_config[num_players] = 0.0
    for hand_index in range(num_hands):
        num_players = draw_num_players(DEV_SEED, STREAM_ACTOR, hand_index)
        samples_by_config[num_players] += MOVES_PER_HAND[num_players]

    equal_share = sum(samples_by_config.values()) / len(samples_by_config)
    for samples in samples_by_config.values():
        assert samples == pytest.approx(equal_share, rel=tolerance)


def test_samples_are_counted_under_the_config_they_came_from():
    # catches: samples credited to the wrong config; hands counted instead of samples.
    config_names = ("3p1d", "4p1d", "5p1d", "6p2d", "7p2d", "8p2d")
    batch = []
    expected_counts = {}
    for name in config_names:
        hand_samples, _ = dealt_hand_samples(int(name[0]))
        batch.extend(hand_samples)
        expected_counts[name] = len(hand_samples)
    # Hands of different lengths, so two configs swapped cannot give the same counts.
    assert len(set(expected_counts.values())) == len(config_names)

    assert count_samples_by_config(batch) == expected_counts


def test_training_streams_are_not_evaluation_streams():
    name = hand_stream_name(DEV_SEED, STREAM_ACTOR, STREAM_HAND)
    # The evaluation and throughput streams for the same numbers (characterize.py): one per
    # hand, and one per worker and hand. Both start with the seed's digits.
    assert name != f"{DEV_SEED}:{STREAM_HAND}"
    assert name != f"{DEV_SEED}:{STREAM_ACTOR}:{STREAM_HAND}"
    # The prefix is what keeps them apart for every seed: no evaluation stream starts with it.
    assert name.startswith("train:")


def test_actor_plays_the_hands_its_stream_names():
    # Epsilon 0 and fixed weights: a hand is then fully set by the rng it is dealt and played
    # from, so equal samples mean equal streams.
    q_net = seeded_net()

    # actor_loop sets torch to one thread for its own process. Here it runs in the test
    # process, so the setting is put back afterwards for the tests that follow.
    threads_before = torch.get_num_threads()
    hands_by_actor = []
    try:
        for actor_id in range(STREAM_GATE_ACTORS):
            sample_queue = StoppingQueue(STREAM_GATE_HANDS)
            with pytest.raises(QueueFull):
                actor_loop(actor_id, DEV_SEED, q_net, sample_queue, 0.0, HISTORY_WINDOW)

            hands = []
            for item_index in range(len(sample_queue.items)):
                queued_item = sample_queue.items[item_index]
                queued_actor_id, hand_index, held_updates, samples, num_extra_rows = queued_item
                # Each queued item is labelled with the actor and the hand number that played
                # it; the old actor holds no copy of the weights, so it has no version.
                assert queued_actor_id == actor_id
                assert hand_index == item_index
                assert held_updates is None
                # ExIt is off by default, so no sample is an extra row.
                assert num_extra_rows == 0
                hands.append(samples)
            assert len(hands) == STREAM_GATE_HANDS
            hands_by_actor.append(hands)
    finally:
        torch.set_num_threads(threads_before)

    # The actor's n-th hand is the hand its stream name gives: seed, actor id and hand number
    # all reach hand_stream_name, and the hand number goes up by one per hand.
    for actor_id in range(STREAM_GATE_ACTORS):
        for hand_index in range(STREAM_GATE_HANDS):
            hand_rng = random.Random(hand_stream_name(DEV_SEED, actor_id, hand_index))
            state = new_hand(NUM_PLAYERS, hand_rng)
            expected_samples, _ = self_play_hand(state, q_net, 0.0, hand_rng)
            assert samples_equal(hands_by_actor[actor_id][hand_index], expected_samples)

    # And those hands really differ: two actors do not play the same deal, and one actor does
    # not play the same deal twice. Without this, training would count one hand many times.
    assert not samples_equal(hands_by_actor[0][0], hands_by_actor[1][0])
    assert not samples_equal(hands_by_actor[0][0], hands_by_actor[0][1])


def test_mixed_actor_deals_the_config_picked_for_each_hand():
    # catches: mixed_configs ignored, so every hand is 4p1d; a hand dealt as another config than
    # the one picked for it.
    q_net = seeded_net()
    # actor_loop sets torch to one thread; put back afterwards, as above.
    threads_before = torch.get_num_threads()
    sample_queue = StoppingQueue(MIXED_GATE_HANDS)
    try:
        with pytest.raises(QueueFull):
            actor_loop(
                MIXED_GATE_ACTOR, DEV_SEED, q_net, sample_queue, 0.0, HISTORY_WINDOW,
                mixed_configs=True,
            )
    finally:
        torch.set_num_threads(threads_before)

    # Every hand is dealt again here from its own stream, as the config its pick names.
    decks_seen = set()
    for hand_index in range(MIXED_GATE_HANDS):
        num_players = draw_num_players(DEV_SEED, MIXED_GATE_ACTOR, hand_index)
        decks_seen.add(CONFIGS[num_players].num_decks)
        hand_rng = random.Random(hand_stream_name(DEV_SEED, MIXED_GATE_ACTOR, hand_index))
        expected_samples, _ = self_play_hand(new_hand(num_players, hand_rng), q_net, 0.0, hand_rng)
        assert samples_equal(sample_queue.items[hand_index][3], expected_samples)
    assert decks_seen == {1, 2}


def test_same_seed_gives_identical_losses_on_mixed_hands():
    # catches: a config pick, a random move or an update that draws from an unseeded stream.
    # A whole run cannot repeat exactly, because which actor delivers first depends on timing. So
    # one actor plays its hands, with many random moves, and the updates run on those.
    threads_before = torch.get_num_threads()
    losses_by_run = []
    try:
        for _ in range(2):
            sample_queue = StoppingQueue(MIXED_GATE_HANDS)
            q_net = seeded_net()
            with pytest.raises(QueueFull):
                actor_loop(
                    MIXED_GATE_ACTOR, DEV_SEED, q_net, sample_queue, BATCHED_EPSILON,
                    HISTORY_WINDOW, mixed_configs=True,
                )
            # One update per hand.
            optimizer = control_optimizer(q_net)
            losses = []
            for queued_item in sample_queue.items:
                loss, _ = learner_step(q_net, optimizer, queued_item[3])
                losses.append(loss)
            losses_by_run.append(losses)
    finally:
        torch.set_num_threads(threads_before)
    assert losses_by_run[0] == losses_by_run[1]


def test_match_actor_carries_the_scores_through_whole_matches():
    # catches: scores not carried to the next hand, scores not reset after a win, a tie at 6 or
    # more ending the match, or a hand's points given to the wrong seat.
    _, match_net = plain_and_match_nets()

    # actor_loop sets torch to one thread; the setting is put back for the tests that follow.
    threads_before = torch.get_num_threads()
    sample_queue = StoppingQueue(MATCH_LOOP_HANDS)
    try:
        with pytest.raises(QueueFull):
            actor_loop(MATCH_LOOP_ACTOR, DEV_SEED, match_net, sample_queue, 0.0, HISTORY_WINDOW)
    finally:
        torch.set_num_threads(threads_before)

    # Play the same hands again, with the scores kept by the match rule written out here rather
    # than by match_model's functions.
    scores = [0] * NUM_PLAYERS
    ties_played_on = 0
    matches_won = 0
    for hand_index in range(MATCH_LOOP_HANDS):
        if max(scores) >= 6:
            ties_played_on += 1

        hand_rng = random.Random(hand_stream_name(DEV_SEED, MATCH_LOOP_ACTOR, hand_index))
        state = new_hand(NUM_PLAYERS, hand_rng)
        state.match_scores = list(scores)
        expected_samples, _ = self_play_hand(state, match_net, 0.0, hand_rng)
        assert samples_equal(sample_queue.items[hand_index][3], expected_samples)

        hand_points = points(state)
        for seat in range(NUM_PLAYERS):
            scores[seat] += int(hand_points[seat])
        # First to 6 with nobody level wins, and the next match starts from nothing.
        ranked_scores = sorted(scores, reverse=True)
        if ranked_scores[0] >= 6 and ranked_scores[0] > ranked_scores[1]:
            matches_won += 1
            scores = [0] * NUM_PLAYERS

    # Without a tie played on and a won match in the run, the checks above would test neither.
    assert ties_played_on > 0
    assert matches_won > 0


def test_exit_actor_plays_the_control_hands_and_adds_their_extra_rows(monkeypatch):
    # catches: ExIt changing the deals or the play; every hand, or every actor, repeating the same
    # draws; the extra rows counted wrong.
    # Half of the close late choices are played out, so which ones are depends on the draws.
    monkeypatch.setattr("stacker.dmc.EXIT_PLAY_OUT_CHANCE", 0.5)
    q_net = seeded_net()
    threads_before = torch.get_num_threads()
    sample_queue = StoppingQueue(STREAM_GATE_HANDS)
    try:
        with pytest.raises(QueueFull):
            actor_loop(
                STREAM_ACTOR, DEV_SEED, q_net, sample_queue, BATCHED_EPSILON, HISTORY_WINDOW,
                exit_arm=True,
            )
    finally:
        torch.set_num_threads(threads_before)

    assert len(sample_queue.items) == STREAM_GATE_HANDS
    for hand_index in range(STREAM_GATE_HANDS):
        samples = sample_queue.items[hand_index][3]
        num_extra_rows = sample_queue.items[hand_index][4]
        stream_name = hand_stream_name(DEV_SEED, STREAM_ACTOR, hand_index)

        # The hand as the control plays it: the same stream, no ExIt.
        control_rng = random.Random(stream_name)
        control_samples, _ = self_play_hand(
            new_hand(NUM_PLAYERS, control_rng), q_net, BATCHED_EPSILON, control_rng
        )
        assert samples_equal(samples[: len(control_samples)], control_samples)
        assert num_extra_rows == len(samples) - len(control_samples)
        assert num_extra_rows > 0

        # The hand played again with this hand's own ExIt stream gives the same extra rows.
        hand_rng = random.Random(stream_name)
        expected_samples, _ = self_play_hand(
            new_hand(NUM_PLAYERS, hand_rng), q_net, BATCHED_EPSILON, hand_rng,
            exit_rng=random.Random(stream_name + ":exit"),
        )
        assert samples_equal(samples, expected_samples)


def chair_hand(monkeypatch, fixed_seats=(CHAIR_TEST_SEAT,)):
    """
    Plays one dev-seed hand with a fresh seeded net in every seat but fixed_seats, which
    heuristic_agent plays. A spy wrapping heuristic_agent is passed as fixed_agent and play_out
    is wrapped, so the test sees what the fixed agent was asked and what the hand scored.
    fixed_seats: tuple of seats; the default is the heuristic chair's one seat.
    Returns (samples, trace, fixed_calls, hand_points):
      fixed_calls: list in call order of (seat the observation was for, action returned).
      hand_points: the final score per seat, as play_out gave it.
    """
    fixed_calls = []
    played = []

    def spy_heuristic(observation, actions, rng):
        action = heuristic_agent(observation, actions, rng)
        fixed_calls.append((observation.seat, action))
        return action

    def recording_play_out(state, agents, rng):
        trace, hand_points = play_out(state, agents, rng)
        played.append(hand_points)
        return trace, hand_points

    # self_play_hand looks play_out up in stacker.dmc when it runs, so this is what it uses.
    monkeypatch.setattr("stacker.dmc.play_out", recording_play_out)
    rng = random.Random(DEV_SEED)
    state = new_hand(NUM_PLAYERS, rng)
    samples, trace = self_play_hand(
        state, seeded_net(), EPSILON, rng, HISTORY_WINDOW, fixed_seats, spy_heuristic
    )
    return samples, trace, fixed_calls, played[0]


def test_chair_seat_is_played_by_the_heuristic(monkeypatch):
    # catches: the net playing the chair seat, or the heuristic sat in the wrong seat.
    samples, trace, fixed_calls, hand_points = chair_hand(monkeypatch)

    # The chair seat's turns, in play order, as the trace records them.
    chair_turns = []
    for seat, action in trace:
        if seat == CHAIR_TEST_SEAT:
            chair_turns.append((seat, action))

    # The heuristic was asked once per chair turn, only ever for the chair seat, and every move
    # it gave is the move the trace shows: so it, and nothing else, played that seat.
    assert len(chair_turns) > 0
    assert fixed_calls == chair_turns


def test_chair_decisions_are_not_samples(monkeypatch):
    # catches: the chair's decisions stored as samples, or a net seat's decisions dropped.
    samples, trace, fixed_calls, hand_points = chair_hand(monkeypatch)

    # The net's turns: the trace with the chair seat's turns skipped.
    net_turns = []
    for seat, action in trace:
        if seat != CHAIR_TEST_SEAT:
            net_turns.append((seat, action))

    # One sample per net turn, in the same order: each stores the action that turn played and
    # carries that turn's seat's final score.
    assert len(samples) == len(net_turns)
    for (seat, action), sample in zip(net_turns, samples):
        state_vector, history, history_mask, taken_action, hand_return = sample
        assert np.array_equal(taken_action[0], encode_action(action))
        assert hand_return == float(hand_points[seat])


def test_three_fixed_seats_leave_one_learning_seat(monkeypatch):
    # catches: only the first fixed seat honored, or the fixed agent sat in the wrong seats
    # (Stage 2 best response: one learning seat against 3 frozen ones).
    samples, trace, fixed_calls, hand_points = chair_hand(monkeypatch, BR_FIXED_SEATS)

    # Split the trace into the learning seat's turns and the fixed seats' turns.
    learning_turns = []
    fixed_turns = []
    for seat, action in trace:
        if seat in BR_FIXED_SEATS:
            fixed_turns.append((seat, action))
        else:
            learning_turns.append((seat, action))

    # The fixed agent played every fixed turn and nothing else.
    assert fixed_calls == fixed_turns
    # Every sample is the learning seat's, one per turn, in order, scored with its final points.
    assert len(learning_turns) > 0
    assert len(samples) == len(learning_turns)
    for (seat, action), sample in zip(learning_turns, samples):
        assert seat == BR_LEARNING_SEAT
        state_vector, history, history_mask, taken_action, hand_return = sample
        assert np.array_equal(taken_action[0], encode_action(action))
        assert hand_return == float(hand_points[BR_LEARNING_SEAT])


def test_chair_seat_is_uniform():
    # catches: a fixed chair seat, or a draw that can never pick some seat (randrange(3)).
    counts = [0] * NUM_PLAYERS
    for hand_index in range(CHAIR_DRAWS):
        # The draw comes after the deal from the same rng, as in actor_loop.
        hand_rng = random.Random(hand_stream_name(DEV_SEED, STREAM_ACTOR, hand_index))
        state = new_hand(NUM_PLAYERS, hand_rng)
        counts[draw_chair_seat(hand_rng, len(state.hands))] += 1

    for seat in range(NUM_PLAYERS):
        assert CHAIR_COUNT_LOW <= counts[seat] <= CHAIR_COUNT_HIGH, counts


def test_actor_plays_the_chair_its_stream_names():
    # catches: actor_loop ignoring heuristic_chair, or drawing the seat before the deal or from
    # another rng (either way the hand differs from the one its stream name gives).
    q_net = seeded_net()
    threads_before = torch.get_num_threads()
    sample_queue = StoppingQueue(STREAM_GATE_HANDS)
    try:
        with pytest.raises(QueueFull):
            actor_loop(0, DEV_SEED, q_net, sample_queue, 0.0, HISTORY_WINDOW, True)
    finally:
        torch.set_num_threads(threads_before)

    # Each queued hand is the hand its stream deals, with the chair seat drawn just after the
    # deal from the same rng, played at epsilon 0.
    assert len(sample_queue.items) == STREAM_GATE_HANDS
    for hand_index in range(STREAM_GATE_HANDS):
        hand_rng = random.Random(hand_stream_name(DEV_SEED, 0, hand_index))
        state = new_hand(NUM_PLAYERS, hand_rng)
        chair_seat = draw_chair_seat(hand_rng, len(state.hands))
        expected_samples, _ = self_play_hand(
            state, q_net, 0.0, hand_rng, HISTORY_WINDOW, (chair_seat,), heuristic_agent
        )
        queued_samples = sample_queue.items[hand_index][3]
        assert samples_equal(queued_samples, expected_samples)


def test_actor_plays_the_frozen_seats_its_stream_names(tmp_path):
    # catches: actor_loop ignoring fixed_policy; the learning seat drawn before the deal or from
    # another rng; the learning seat counted among the fixed seats; the frozen net read at the
    # learner's window or swapped for the learner's net; the frozen seats exploring.
    torch.manual_seed(FROZEN_NET_SEED)
    frozen_net = QNet()
    checkpoint_path = tmp_path / "checkpoint_000000.pt"
    torch.save(frozen_net.state_dict(), checkpoint_path)
    frozen_config = {"history_window": FROZEN_WINDOW}
    for key in ("width", "hidden_layers", "history_hidden"):
        frozen_config[key] = CONTROL_NET_CONFIG[key]
    with open(tmp_path / "config.json", "w") as config_file:
        json.dump(frozen_config, config_file)

    q_net = seeded_net()
    threads_before = torch.get_num_threads()
    sample_queue = StoppingQueue(STREAM_GATE_HANDS)
    try:
        with pytest.raises(QueueFull):
            actor_loop(
                0,
                DEV_SEED,
                q_net,
                sample_queue,
                BR_GATE_EPSILON,
                HISTORY_WINDOW,
                frozen_agent=fixed_policy_agent(str(checkpoint_path)),
            )
    finally:
        torch.set_num_threads(threads_before)

    # Each queued hand is its stream's deal, the learning seat drawn just after it from the same
    # rng, the other three seats played greedily by the saved net at its own window.
    expected_agent = functools.partial(checkpoint_agent, frozen_net.eval(), FROZEN_WINDOW)
    assert len(sample_queue.items) == STREAM_GATE_HANDS
    for hand_index in range(STREAM_GATE_HANDS):
        hand_rng = random.Random(hand_stream_name(DEV_SEED, 0, hand_index))
        state = new_hand(NUM_PLAYERS, hand_rng)
        learning_seat = draw_chair_seat(hand_rng, len(state.hands))
        frozen_seats = []
        for seat in range(NUM_PLAYERS):
            if seat != learning_seat:
                frozen_seats.append(seat)
        expected_samples, _ = self_play_hand(
            state,
            q_net,
            BR_GATE_EPSILON,
            hand_rng,
            HISTORY_WINDOW,
            tuple(frozen_seats),
            expected_agent,
        )
        queued_samples = sample_queue.items[hand_index][3]
        assert samples_equal(queued_samples, expected_samples)


def save_start_checkpoint(folder, net_config):
    """
    Saves a θ₀ the way train does: a checkpoint file with its run's config.json beside it.
    folder: a pathlib.Path; net_config: the config.json dict.
    Returns (path of the checkpoint, the saved net). The net is seeded off DEV_SEED, so a run
    that ignores the file starts from other weights.
    """
    torch.manual_seed(FROZEN_NET_SEED)
    start_net = QNet(
        width=net_config["width"],
        hidden_layers=net_config["hidden_layers"],
        history_hidden=net_config["history_hidden"],
    )
    checkpoint_path = folder / "checkpoint_000000.pt"
    torch.save(start_net.state_dict(), checkpoint_path)
    with open(folder / "config.json", "w") as config_file:
        json.dump(net_config, config_file)
    return checkpoint_path, start_net


def same_weights(net, other_net):
    """True when two nets hold bit-identical weights under the same names."""
    state = net.state_dict()
    other_state = other_net.state_dict()
    if state.keys() != other_state.keys():
        return False
    for name in state:
        if not torch.equal(state[name].cpu(), other_state[name].cpu()):
            return False
    return True


def test_best_response_starts_from_theta_zero_and_hands_the_actors_its_policy(
    tmp_path, monkeypatch
):
    # catches: start_checkpoint read but not loaded, or loaded after the actors' net copied the
    #   seed's weights (the actors would play θ₀'s neighbour, not θ₀); checkpoint_000000 saved
    #   from the seed's net.
    # catches: fixed_policy accepted by train but never passed to the actors, so the run is
    #   self-play recorded as a best response.
    # Learning rate 0 makes every update a no-op, so all three nets must still equal θ₀.
    actor_arguments = []
    real_context = torch.multiprocessing.get_context("spawn")

    class RecordingContext:
        Queue = real_context.Queue

        def Process(self, target, args, daemon):
            actor_arguments.append(args)
            return real_context.Process(target=target, args=args, daemon=daemon)

    def recording_get_context(method):
        return RecordingContext()

    start_folder = tmp_path / "start"
    start_folder.mkdir()
    checkpoint_path, start_net = save_start_checkpoint(start_folder, CONTROL_NET_CONFIG)
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    monkeypatch.setattr(torch.multiprocessing, "get_context", recording_get_context)
    q_net, actor_net = train(
        DEV_SEED,
        SMOKE_ACTORS,
        run_dir,
        SMOKE_UPDATES,
        samples_per_update=SMOKE_SAMPLES_PER_UPDATE,
        checkpoint_every=SMOKE_UPDATES,
        learning_rate=0.0,
        optimizer="adam",
        fixed_policy=FIXED_POLICY_RANDOM,
        start_checkpoint=str(checkpoint_path),
    )

    untrained = QNet()
    untrained.load_state_dict(
        torch.load(run_dir / "checkpoint_000000.pt", map_location="cpu", weights_only=True)
    )
    assert same_weights(q_net, start_net)
    assert same_weights(actor_net, start_net)
    assert same_weights(untrained, start_net)
    # actor_loop's eighth argument is the frozen agent, built once in train.
    assert len(actor_arguments) == SMOKE_ACTORS
    for arguments in actor_arguments:
        assert arguments[7] is random_agent


def test_named_fixed_policies_are_the_agents_they_name():
    # catches: a name dispatched to the wrong agent, so the greedy known-answer check or a
    # heuristic best response trains against another opponent than its config.json records.
    assert fixed_policy_agent(FIXED_POLICY_RANDOM) is random_agent
    assert fixed_policy_agent(FIXED_POLICY_GREEDY) is greedy_agent
    assert fixed_policy_agent(FIXED_POLICY_HEURISTIC) is heuristic_agent


def test_best_response_refuses_to_start_from_random_weights(tmp_path):
    # catches: a direct train() call running a best response from the seed's random weights,
    # which would attack π₀ from scratch instead of from the policy being tested.
    with pytest.raises(ValueError, match="start_checkpoint"):
        train(DEV_SEED, SMOKE_ACTORS, tmp_path, SMOKE_UPDATES, fixed_policy=FIXED_POLICY_RANDOM)


def test_self_play_from_a_checkpoint_starts_from_its_weights(tmp_path):
    # catches: self-play given a start checkpoint that silently begins from the seed's random
    # weights, in the learner's net, the actors' net or the first checkpoint.
    # Learning rate 0 makes every update a no-op, so all three must still equal the saved net.
    start_folder = tmp_path / "start"
    start_folder.mkdir()
    checkpoint_path, start_net = save_start_checkpoint(start_folder, CONTROL_NET_CONFIG)
    run_dir = tmp_path / "run"
    q_net, actor_net = train(
        DEV_SEED,
        SMOKE_ACTORS,
        run_dir,
        SMOKE_UPDATES,
        samples_per_update=SMOKE_SAMPLES_PER_UPDATE,
        checkpoint_every=SMOKE_UPDATES,
        learning_rate=0.0,
        optimizer="adam",
        start_checkpoint=str(checkpoint_path),
    )

    first_net = QNet()
    first_net.load_state_dict(
        torch.load(run_dir / "checkpoint_000000.pt", map_location="cpu", weights_only=True)
    )
    assert same_weights(q_net, start_net)
    assert same_weights(actor_net, start_net)
    assert same_weights(first_net, start_net)


def test_fast_actors_start_from_the_checkpoints_weights(tmp_path, monkeypatch):
    # catches: a fast-actor run from a saved net whose actors play their first hands with the
    # seed's random weights. The learner's own copy cannot show it: its first write would replace
    # the random weights, so the actors' nets are copied here as train makes them.
    start_folder = tmp_path / "start"
    start_folder.mkdir()
    checkpoint_path, start_net = save_start_checkpoint(start_folder, CONTROL_NET_CONFIG)
    nets_at_start = []

    def recording_make_shared_nets(context, device_names, net):
        shared_nets, version = make_shared_nets(context, device_names, net)
        for shared_net in shared_nets:
            nets_at_start.append(copy.deepcopy(shared_net))
        return shared_nets, version

    monkeypatch.setattr("stacker.dmc.make_shared_nets", recording_make_shared_nets)
    train(
        DEV_SEED,
        SMOKE_ACTORS,
        tmp_path / "run",
        1,
        samples_per_update=SMOKE_SAMPLES_PER_UPDATE,
        start_checkpoint=str(checkpoint_path),
        fast_actor=True,
        actor_hands=FAST_GATE_HANDS,
        actor_devices=("cpu",),
    )

    assert len(nets_at_start) == 1
    assert same_weights(nets_at_start[0], start_net)


def test_learning_rate_climbs_to_full_and_stays_there(tmp_path, monkeypatch):
    # catches: a ramp that never reaches the full rate or goes past it; a rate worked out but never
    #   given to the optimizer, or given after the step; a log that names another rate.
    # catches: the ramp leaking into a run that did not ask for one.
    rates_at_step = []

    def recording_learner_step(q_net, optimizer, samples, **settings):
        rates_at_step.append(optimizer.param_groups[0]["lr"])
        return learner_step(q_net, optimizer, samples)

    monkeypatch.setattr("stacker.dmc.learner_step", recording_learner_step)
    # Worked out by hand: 10% plus a quarter of the other 90% per update, for 4 updates.
    shares_with_ramp = [0.1, 0.325, 0.55, 0.775, 1.0, 1.0]
    shares_without_ramp = [1.0] * RAMP_TEST_UPDATES
    for ramp_updates, expected_shares in [
        (RAMP_TEST_LENGTH, shares_with_ramp),
        (0, shares_without_ramp),
    ]:
        rates_at_step.clear()
        run_dir = tmp_path / f"ramp_{ramp_updates}"
        train(
            DEV_SEED,
            SMOKE_ACTORS,
            run_dir,
            RAMP_TEST_UPDATES,
            samples_per_update=SMOKE_SAMPLES_PER_UPDATE,
            checkpoint_every=RAMP_TEST_UPDATES,
            learning_rate=RAMP_TEST_RATE,
            optimizer="adam",
            ramp_updates=ramp_updates,
        )

        expected_rates = []
        for share in expected_shares:
            expected_rates.append(share * RAMP_TEST_RATE)
        logged_rates = []
        for line in (run_dir / "log.jsonl").read_text().splitlines():
            logged_rates.append(json.loads(line)["learning_rate"])
        assert rates_at_step == pytest.approx(expected_rates)
        assert logged_rates == pytest.approx(expected_rates)


def test_best_response_refuses_a_start_net_read_at_another_window(tmp_path):
    # catches: a θ₀ trained on FROZEN_WINDOW moves loaded into a run at HISTORY_WINDOW. The
    # weights load without error (the LSTM takes any number of rows), so only the check stops it.
    start_config = dict(CONTROL_NET_CONFIG)
    start_config["history_window"] = FROZEN_WINDOW
    checkpoint_path, _ = save_start_checkpoint(tmp_path, start_config)
    with pytest.raises(ValueError, match="history moves"):
        train(
            DEV_SEED,
            SMOKE_ACTORS,
            tmp_path / "run",
            SMOKE_UPDATES,
            fixed_policy=FIXED_POLICY_RANDOM,
            start_checkpoint=str(checkpoint_path),
        )


def parameter_count(net):
    """The number of weights in a net: an int."""
    total = 0
    for parameter in net.parameters():
        total += parameter.numel()
    return total


def test_train_passes_the_arm_settings_on(tmp_path, monkeypatch):
    # Every argument is off its default, so one that train accepts and then ignores shows up
    # as a control value below.
    actor_arguments = []
    learner_optimizers = []
    learner_batches = []
    learner_heads = []

    # The real "spawn" context, wrapped so each actor's arguments are seen as it is started.
    real_context = torch.multiprocessing.get_context("spawn")

    class RecordingContext:
        Queue = real_context.Queue

        def Process(self, target, args, daemon):
            actor_arguments.append(args)
            return real_context.Process(target=target, args=args, daemon=daemon)

    def recording_get_context(method):
        return RecordingContext()

    def recording_learner_step(q_net, optimizer, samples, **settings):
        learner_optimizers.append(optimizer)
        learner_batches.append(samples)
        learner_heads.append(q_net.head)
        return 0.0, 0.0

    monkeypatch.setattr(torch.multiprocessing, "get_context", recording_get_context)
    monkeypatch.setattr("stacker.dmc.learner_step", recording_learner_step)
    q_net, actor_net = train(
        DEV_SEED,
        SMOKE_ACTORS,
        tmp_path,
        SMOKE_UPDATES,
        samples_per_update=SMOKE_SAMPLES_PER_UPDATE,
        checkpoint_every=SMOKE_UPDATES,
        learning_rate=ARM_LEARNING_RATE,
        epsilon=0.0,
        optimizer="adam",
        width=ARM_WIDTH,
        hidden_layers=ARM_HIDDEN_LAYERS,
        history_hidden=ARM_HISTORY_HIDDEN,
        history_window=ARM_HISTORY_WINDOW,
        heuristic_chair=True,
        head=HEAD_CLASSIFIER,
    )

    # The sizes and the head reached the learner's net and the actors' net.
    assert parameter_count(q_net) == ARM_CLASSIFIER_PARAMETER_COUNT
    assert parameter_count(actor_net) == ARM_CLASSIFIER_PARAMETER_COUNT
    # The learner was handed the classifier net at every update, so it picked the classifier loss.
    assert learner_heads == [HEAD_CLASSIFIER] * SMOKE_UPDATES

    # The learner trained with the optimizer and the rate that were named, at every update.
    assert len(learner_optimizers) == SMOKE_UPDATES
    for optimizer in learner_optimizers:
        assert type(optimizer) is torch.optim.Adam
        assert optimizer.param_groups[0]["lr"] == ARM_LEARNING_RATE

    # Every actor was started with the run's epsilon and the chair setting: actor_loop's fifth
    # and seventh arguments.
    assert len(actor_arguments) == SMOKE_ACTORS
    for arguments in actor_arguments:
        assert arguments[4] == 0.0
        assert arguments[6] is True

    # The actors encoded at the run's window: every sample the learner got has 96 history rows.
    for samples in learner_batches:
        for sample in samples:
            history = sample[1]
            assert history.shape == (ARM_HISTORY_WINDOW, MOVE_DIM)


def context_with_ready_hands(ready_hands, actor_settings):
    """
    A stand-in for the "spawn" context: training runs with no worker processes.
    ready_hands: list of the queue items the workers would send, handed out in order.
    actor_settings: list; each worker train makes adds a dict of the settings it was given, by name.
    """

    class FilledQueue:
        """Holds the ready hands."""

        def __init__(self, maxsize):
            # Packed as a real actor sends them.
            self.items = []
            for actor_id, hand_index, held_updates, samples, extra_rows in ready_hands:
                self.items.append(
                    (actor_id, hand_index, held_updates, pack_hand(samples), extra_rows)
                )

        def get(self, timeout):
            return self.items.pop(0)

    class ActorNeverStarted:
        """Keeps the settings an actor was given and starts no process."""

        def __init__(self, target, args, daemon):
            actor_settings.append(inspect.signature(target).bind(*args).arguments)

        def start(self):
            pass

        def terminate(self):
            pass

        def join(self):
            pass

    class FakeContext:
        Queue = FilledQueue
        Process = ActorNeverStarted
        # The real shared counter: a fast-actor run's learner raises it at every update. Taken from
        # the standard library, since the tests replace torch's get_context with this stand-in.
        Value = staticmethod(multiprocessing.get_context("spawn").Value)

    return FakeContext()


def test_train_turns_exit_on_in_every_actor_and_counts_its_rows(tmp_path, monkeypatch):
    # catches: an "ExIt" run whose actors never got the switch, which is the control under the
    # arm's name; the log's count restarting at each update instead of running on.
    samples, _ = dealt_hand_samples()
    ready_hands = []
    for hand_index in range(len(EXIT_COUNTS)):
        ready_hands.append((0, hand_index, None, samples, EXIT_COUNTS[hand_index]))
    actor_settings = []

    def fake_get_context(method):
        return context_with_ready_hands(ready_hands, actor_settings)

    monkeypatch.setattr(torch.multiprocessing, "get_context", fake_get_context)
    # One hand fills one batch, so update n trains on hand n.
    train(
        DEV_SEED,
        SMOKE_ACTORS,
        tmp_path,
        len(EXIT_COUNTS),
        samples_per_update=len(samples),
        exit_arm=True,
    )

    assert len(actor_settings) == SMOKE_ACTORS
    for settings in actor_settings:
        assert settings["exit_arm"] is True

    logged_totals = []
    with open(tmp_path / "log.jsonl") as log_file:
        for line in log_file:
            logged_totals.append(json.loads(line)["extra_rows_total"])
    assert logged_totals == EXIT_RUNNING_TOTALS


@pytest.mark.parametrize("fast_actor", [False, True])
def test_train_turns_mixed_configs_on_in_every_actor(tmp_path, monkeypatch, fast_actor):
    # catches: a generalist run whose actors, of either kind, never got the switch, and so deal
    # 4p1d only.
    samples, _ = dealt_hand_samples()
    # A fast actor's queue item says which update its weights came from; actor_loop's says None.
    held_updates = None
    if fast_actor:
        held_updates = 0
    actor_settings = []

    def fake_get_context(method):
        return context_with_ready_hands([(0, 0, held_updates, samples, 0)], actor_settings)

    monkeypatch.setattr(torch.multiprocessing, "get_context", fake_get_context)
    train(
        DEV_SEED,
        SMOKE_ACTORS,
        tmp_path,
        1,
        samples_per_update=len(samples),
        mixed_configs=True,
        fast_actor=fast_actor,
    )

    assert len(actor_settings) == SMOKE_ACTORS
    for settings in actor_settings:
        assert settings["mixed_configs"] is True


def transformer_config():
    """The config.json keys of a run that trains the small transformer."""
    config = {"net": NET_TRANSFORMER, "history_window": TRANSFORMER_WINDOW}
    config.update(SMALL_TRANSFORMER)
    return config


def test_a_saved_transformer_plays_the_same_after_loading(tmp_path):
    # catches: a size or the window not read from the config. The number of heads is the one that
    # torch cannot notice: the weights have the same shapes for any number.
    # Built without build_net, which the loader uses: a size it drops must not be missing here too.
    torch.manual_seed(DEV_SEED)
    net = TransformerNet(window=TRANSFORMER_WINDOW, **SMALL_TRANSFORMER)
    checkpoint_path = tmp_path / "checkpoint_000001.pt"
    torch.save(net.state_dict(), checkpoint_path)

    loaded_net, history_window = load_checkpoint_net(checkpoint_path, transformer_config())
    assert history_window == TRANSFORMER_WINDOW
    _, batch, _, _ = mixed_batch()
    with torch.no_grad():
        assert torch.equal(loaded_net(*batch), net(*batch))


@pytest.mark.parametrize("move_attention", [False, True])
@pytest.mark.parametrize("fast_actor", [False, True])
def test_train_gives_learner_and_actors_the_same_transformer(
    tmp_path, monkeypatch, fast_actor, move_attention
):
    # catches: actors, of either kind, playing on another net or window than the learner's; the
    # decay, the clip or the part size lost on the way to the fresh update or the reuse update; a
    # warmup that skips AdamW's second group, the weights with no decay; 16-bit blocks that never
    # reach the learner, or that reach the actors, whose play must match later scoring.
    samples, _ = dealt_hand_samples()
    held_updates = None
    if fast_actor:
        held_updates = 0
    actor_settings = []
    update_settings = []
    decays_in_updates = []
    rates_in_updates = []

    def fake_get_context(method):
        return context_with_ready_hands([(0, 0, held_updates, samples, 0)], actor_settings)

    # Changes no weights, so the actors' net must still equal the learner's.
    def recording_learner_step(q_net, optimizer, samples, **settings):
        update_settings.append(settings)
        decays_in_updates.append(optimizer.param_groups[0]["weight_decay"])
        for parameter_group in optimizer.param_groups:
            rates_in_updates.append(parameter_group["lr"])
        return 0.0, 0.0

    monkeypatch.setattr(torch.multiprocessing, "get_context", fake_get_context)
    monkeypatch.setattr("stacker.dmc.learner_step", recording_learner_step)
    q_net, _ = train(
        DEV_SEED,
        SMOKE_ACTORS,
        tmp_path,
        1,
        samples_per_update=len(samples),
        history_window=TRANSFORMER_WINDOW,
        reuse_updates=1,
        learning_rate=ARM_LEARNING_RATE,
        ramp_updates=SCRIPT_RAMP_UPDATES,
        optimizer="adamw",
        mixed_configs=True,
        fast_actor=fast_actor,
        transformer_shape={**SMALL_TRANSFORMER, "move_attention": move_attention},
        weight_decay=TEST_WEIGHT_DECAY,
        max_grad_norm=TEST_GRAD_CAP,
        samples_per_backward=TEST_PART_SIZE,
        half_precision_blocks=True,
    )

    # The fresh update, then the reuse update.
    assert decays_in_updates == [TEST_WEIGHT_DECAY, TEST_WEIGHT_DECAY]
    # A warmup starts at 10% of the rate, in both groups of both updates.
    assert rates_in_updates == pytest.approx([ARM_LEARNING_RATE * 0.1] * 4)
    assert len(update_settings) == 2
    for settings in update_settings:
        assert settings["max_grad_norm"] == TEST_GRAD_CAP
        assert settings["samples_per_backward"] == TEST_PART_SIZE

    # Equal outputs also mean an equal number of heads, which equal weights do not.
    torch.manual_seed(DEV_SEED)
    expected_net, _ = build_net(
        {**transformer_config(), "move_attention": move_attention}
    )
    _, batch, _, _ = mixed_batch()
    assert len(actor_settings) == SMOKE_ACTORS
    net_name = "actor_net"
    if fast_actor:
        net_name = "shared_net"
    assert q_net.half_precision_blocks
    # Off again, to compare the learner's weights and heads in the actors' number format.
    q_net.half_precision_blocks = False
    with torch.no_grad():
        expected_values = expected_net(*batch)
        assert torch.equal(q_net(*batch), expected_values)
        for settings in actor_settings:
            assert settings["history_window"] == TRANSFORMER_WINDOW
            assert not settings[net_name].half_precision_blocks
            assert torch.equal(settings[net_name](*batch), expected_values)


def test_train_refuses_a_transformer_on_the_mlp_arms(tmp_path):
    # catches: a transformer let through where the head, the input or the seats are the MLP's.
    refused_arms = [
        {"heuristic_chair": True},
        # The file is never read: the refusal comes first.
        {"fixed_policy": FIXED_POLICY_GREEDY, "start_checkpoint": "never-read.pt"},
        {"oracle_ranks": ORACLE_GROUPS["2s"]},
        {"exit_arm": True},
        {"head": HEAD_CLASSIFIER},
        {"head": HEAD_MATCH, "match_blend": (1.0, 0.0, 0.0)},
    ]
    for arm_settings in refused_arms:
        with pytest.raises(ValueError, match="a transformer"):
            train(
                DEV_SEED,
                SMOKE_ACTORS,
                tmp_path,
                SMOKE_UPDATES,
                transformer_shape=SMALL_TRANSFORMER,
                **arm_settings,
            )


def test_train_logs_the_samples_of_each_config_trained_on(tmp_path, monkeypatch):
    # catches: the totals restarting at each update; samples still waiting for a batch counted as
    # trained on.
    short_hand, _ = dealt_hand_samples(3)
    long_hand, _ = dealt_hand_samples(6)
    # The first batch is the whole 3p1d hand and the start of the 6p2d one. The second is all 6p2d
    # and leaves some of that hand waiting.
    first_batch_long = 5
    batch_size = len(short_hand) + first_batch_long
    assert len(long_hand) > first_batch_long + batch_size
    ready_hands = [(0, 0, None, short_hand, 0), (0, 1, None, long_hand, 0)]

    def fake_get_context(method):
        return context_with_ready_hands(ready_hands, [])

    monkeypatch.setattr(torch.multiprocessing, "get_context", fake_get_context)
    train(DEV_SEED, SMOKE_ACTORS, tmp_path, 2, samples_per_update=batch_size, mixed_configs=True)

    logged_counts = []
    with open(tmp_path / "log.jsonl") as log_file:
        for line in log_file:
            logged_counts.append(json.loads(line)["samples_by_config"])
    no_samples = {"4p1d": 0, "5p1d": 0, "7p2d": 0, "8p2d": 0}
    assert logged_counts == [
        {"3p1d": len(short_hand), "6p2d": first_batch_long, **no_samples},
        {"3p1d": len(short_hand), "6p2d": first_batch_long + batch_size, **no_samples},
    ]


def test_train_refuses_mixed_configs_with_the_4p1d_arms(tmp_path):
    # catches: an arm built for 4p1d let through on all six configs.
    refused_arms = [
        {"heuristic_chair": True},
        # The file is never read: the refusal comes first.
        {"fixed_policy": FIXED_POLICY_GREEDY, "start_checkpoint": "never-read.pt"},
        {"oracle_ranks": ORACLE_GROUPS["2s"]},
        {"exit_arm": True},
        {"head": HEAD_MATCH, "match_blend": (1.0, 0.0, 0.0)},
    ]
    for arm_settings in refused_arms:
        with pytest.raises(ValueError, match="mixed_configs"):
            train(
                DEV_SEED, SMOKE_ACTORS, tmp_path, SMOKE_UPDATES, mixed_configs=True, **arm_settings
            )


def test_train_runs_a_match_net_with_its_blend_and_win_weight(tmp_path, monkeypatch):
    # catches: a match run that starts from random weights; workers whose net picks moves by
    # another blend than the run's; win's loss weight missing from the fresh update, the reuse
    # update or the log's learned-nothing loss.
    start_folder = tmp_path / "start"
    start_folder.mkdir()
    checkpoint_path, start_net = save_start_checkpoint(start_folder, CONTROL_NET_CONFIG)
    expected_net = QNet(head=HEAD_MATCH, match_blend=MATCH_ARM_BLEND)
    load_plain_weights(expected_net, start_net)

    # One hand at 0-0-0-0 fills the one batch of this run.
    rng = random.Random(DEV_SEED)
    samples, _ = self_play_hand(new_hand(NUM_PLAYERS, rng), expected_net, EPSILON, rng)
    actor_settings = []
    weights_in_updates = []

    def fake_get_context(method):
        return context_with_ready_hands([(0, 0, None, samples, 0)], actor_settings)

    # Changes no weights, so the nets must still equal the start net after the run.
    def recording_learner_step(q_net, optimizer, samples, **settings):
        weights_in_updates.append(settings["win_loss_weight"])
        return 0.0, 0.0

    monkeypatch.setattr(torch.multiprocessing, "get_context", fake_get_context)
    monkeypatch.setattr("stacker.dmc.learner_step", recording_learner_step)
    run_dir = tmp_path / "run"
    q_net, _ = train(
        DEV_SEED,
        SMOKE_ACTORS,
        run_dir,
        1,
        samples_per_update=len(samples),
        head=HEAD_MATCH,
        start_checkpoint=str(checkpoint_path),
        reuse_updates=1,
        match_blend=MATCH_ARM_BLEND,
        win_loss_weight=TEST_WIN_LOSS_WEIGHT,
    )

    assert same_weights(q_net, expected_net)
    assert q_net.match_blend.tolist() == list(MATCH_ARM_BLEND)
    assert len(actor_settings) == SMOKE_ACTORS
    for settings in actor_settings:
        assert same_weights(settings["actor_net"], expected_net)
        assert settings["actor_net"].match_blend.tolist() == list(MATCH_ARM_BLEND)

    # The fresh update, then the reuse update.
    assert weights_in_updates == [TEST_WIN_LOSS_WEIGHT, TEST_WIN_LOSS_WEIGHT]
    # A net that has learned nothing misses each target by its variance over the batch.
    target_columns = ([], [], [])
    for sample in samples:
        for column, target in zip(target_columns, sample[4]):
            column.append(target)
    points_variance = statistics.pvariance(target_columns[0])
    elo_variance = statistics.pvariance(target_columns[1])
    win_variance = statistics.pvariance(target_columns[2])
    log_line = json.loads((run_dir / "log.jsonl").read_text())
    expected_loss = points_variance + elo_variance + TEST_WIN_LOSS_WEIGHT * win_variance
    assert log_line["return_variance"] == pytest.approx(expected_loss, rel=1e-5)


@pytest.mark.parametrize("net_kind", [NET_MLP, NET_TRANSFORMER])
def test_saved_optimizer_continues_the_run_exactly(tmp_path, monkeypatch, net_kind):
    # catches: no optimizer file at a checkpoint, or one that holds another update's memory.
    # catches: a continued run that starts the optimizer with no memory.
    # catches: a transformer that continues with other heads or another decay than it had. Neither
    # shows by itself: both the weights and the optimizer's memory still fit.
    # The first run makes two updates and saves after each. A second run starts from the files of
    # update 1 and makes one update on the same hand, so it must reach the first run's weights.
    rng = random.Random(DEV_SEED)
    samples, _ = self_play_hand(new_hand(NUM_PLAYERS, rng), seeded_net(), EPSILON, rng)
    net_config = CONTROL_NET_CONFIG
    net_settings = {"optimizer": "adam"}
    if net_kind == NET_TRANSFORMER:
        # The hand above was encoded at the default window, so the net is built for that one.
        net_config = {**transformer_config(), "history_window": HISTORY_WINDOW}
        net_settings = {
            "optimizer": "adamw",
            "weight_decay": TEST_WEIGHT_DECAY,
            "transformer_shape": SMALL_TRANSFORMER,
        }
    # The same hand fills every batch.
    ready_hands = [(0, 0, None, samples, 0), (0, 1, None, samples, 0)]

    def fake_get_context(method):
        return context_with_ready_hands(ready_hands, [])

    monkeypatch.setattr(torch.multiprocessing, "get_context", fake_get_context)
    first_dir = tmp_path / "first"
    first_dir.mkdir()
    with open(first_dir / "config.json", "w") as config_file:
        json.dump(net_config, config_file)
    train(
        DEV_SEED,
        SMOKE_ACTORS,
        first_dir,
        2,
        samples_per_update=len(samples),
        checkpoint_every=1,
        **net_settings,
    )

    ready_hands = [(0, 0, None, samples, 0)]

    def continue_run(run_name, settings):
        continued_net, _ = train(
            DEV_SEED,
            SMOKE_ACTORS,
            tmp_path / run_name,
            1,
            samples_per_update=len(samples),
            checkpoint_every=1,
            start_checkpoint=str(first_dir / "checkpoint_000001.pt"),
            continue_optimizer=True,
            **settings,
        )
        return continued_net

    continued_net = continue_run("continued", net_settings)
    first_net, _ = load_checkpoint_net(first_dir / "checkpoint_000002.pt", net_config)
    assert same_weights(continued_net, first_net)

    if net_kind == NET_TRANSFORMER:
        other_heads = {**SMALL_TRANSFORMER, "num_heads": 4}
        with pytest.raises(ValueError, match="num_heads"):
            continue_run("other-heads", {**net_settings, "transformer_shape": other_heads})
        with pytest.raises(ValueError, match="decays"):
            continue_run("other-decay", {**net_settings, "weight_decay": 0.0})


def test_two_actors_feed_the_learner(tmp_path):
    q_net, actor_net = train(
        DEV_SEED,
        SMOKE_ACTORS,
        tmp_path,
        SMOKE_UPDATES,
        samples_per_update=SMOKE_SAMPLES_PER_UPDATE,
        checkpoint_every=SMOKE_UPDATES,
    )

    log_lines = []
    with open(tmp_path / "log.jsonl") as log_file:
        for line in log_file:
            log_lines.append(json.loads(line))
    assert len(log_lines) == SMOKE_UPDATES
    for line_index, log_line in enumerate(log_lines):
        assert math.isfinite(log_line["loss"])
        assert math.isfinite(log_line["gradient_norm"])
        # samples_total is the learning curve's x-axis: the samples trained on so far.
        assert log_line["samples_total"] == (line_index + 1) * SMOKE_SAMPLES_PER_UPDATE
        # Returns are 0, 1 or 2, so a batch's variance is at most 1 (half 0s, half 2s), and
        # above 0 unless every decision in the batch had the same return.
        assert 0.0 < log_line["return_variance"] <= MAX_RETURN_VARIANCE

    # samples_by_actor is a running total, so the last line counts the whole run: both actors
    # delivered, and together at least what the updates used.
    samples_by_actor = log_lines[-1]["samples_by_actor"]
    assert len(samples_by_actor) == SMOKE_ACTORS
    for count in samples_by_actor:
        assert count > 0
    assert sum(samples_by_actor) >= SMOKE_UPDATES * SMOKE_SAMPLES_PER_UPDATE
    # The old actors play on the shared net itself, so no lag is measured.
    assert log_lines[-1]["actor_lag_mean"] is None
    assert log_lines[-1]["actor_lag_max"] is None

    # Equation 12: after the last update the actors' net holds the learner's weights.
    learner_weights = q_net.state_dict()
    actor_weights = actor_net.state_dict()
    for name in learner_weights:
        assert torch.equal(actor_weights[name], learner_weights[name]), name

    # The last checkpoint loads into a fresh net and holds those same weights.
    restored = QNet()
    restored.load_state_dict(torch.load(tmp_path / f"checkpoint_{SMOKE_UPDATES:06d}.pt"))
    restored_weights = restored.state_dict()
    for name in learner_weights:
        assert torch.equal(restored_weights[name], learner_weights[name]), name

    # Checkpoint 0 is the untrained net: the weights QNet() draws right after the seed is set.
    # It is the point every later checkpoint is compared with, so one saved after any update,
    # or from another seed, would shift the whole learning curve.
    torch.manual_seed(DEV_SEED)
    untrained_weights = QNet().state_dict()
    saved_weights = torch.load(tmp_path / f"checkpoint_{0:06d}.pt")
    assert set(saved_weights) == set(untrained_weights)
    for name in untrained_weights:
        assert torch.equal(saved_weights[name], untrained_weights[name]), name


def test_shuffle_control_is_off_unless_asked_for(tmp_path, monkeypatch):
    # Flag off: shuffle_returns is never called, so the learner trains on the real pairing.
    shuffle_calls, learner_batches, log_lines = recorded_train(
        monkeypatch, tmp_path / "plain", False
    )
    assert shuffle_calls == []
    assert len(learner_batches) == SMOKE_UPDATES

    # The logged return variance is the variance of the returns the learner was handed,
    # dividing by the batch size (pvariance), not by one less.
    for batch, log_line in zip(learner_batches, log_lines):
        expected_variance = statistics.pvariance(returns_of(batch))
        logged_variance = log_line["return_variance"]
        assert logged_variance == pytest.approx(expected_variance, abs=VARIANCE_TOLERANCE)

    # Flag on: one shuffle per update, on a full batch, and the learner gets its result.
    shuffle_calls, learner_batches, log_lines = recorded_train(
        monkeypatch, tmp_path / "shuffled", True
    )
    assert len(shuffle_calls) == SMOKE_UPDATES
    assert len(learner_batches) == SMOKE_UPDATES
    for shuffle_call, batch, log_line in zip(shuffle_calls, learner_batches, log_lines):
        handed_in, shuffled = shuffle_call
        assert len(handed_in) == SMOKE_SAMPLES_PER_UPDATE
        # `is`: the learner's batch is the very list the shuffle returned, not the real one.
        assert batch is shuffled
        assert returns_of(batch) != returns_of(handed_in)
        # A shuffle keeps the numbers, so the logged variance is the same as the real batch's.
        expected_variance = statistics.pvariance(returns_of(handed_in))
        logged_variance = log_line["return_variance"]
        assert logged_variance == pytest.approx(expected_variance, abs=VARIANCE_TOLERANCE)


def test_used_run_directory_is_refused(tmp_path):
    # A log.jsonl marks an earlier run. train must stop before starting any actor, so this
    # test is instant: nothing is spawned.
    log_path = tmp_path / "log.jsonl"
    log_path.write_text("earlier run\n")
    with pytest.raises(FileExistsError):
        train(DEV_SEED, SMOKE_ACTORS, tmp_path, SMOKE_UPDATES)
    # The earlier log is untouched.
    assert log_path.read_text() == "earlier run\n"


def test_training_code_never_names_the_sealed_deals():
    # A text check, not a run: it fails when someone wires data/sealed-deals/ into training.
    for relative_path in TRAINING_CODE_FILES:
        source = (REPO_ROOT / relative_path).read_text()
        assert "sealed-deals" not in source, relative_path
        assert "sealed_deals" not in source, relative_path


def test_train_script_refuses_a_test_seed():
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(REPO_ROOT / "src")
    command = [
        sys.executable, str(REPO_ROOT / "scripts" / "train_dmc.py"),
        "--seed", str(REFUSED_SEED), "--actors", "1", "--updates", "1",
        "--run-name", REFUSED_RUN_NAME,
    ]
    finished = subprocess.run(
        command, cwd=REPO_ROOT, env=environment, capture_output=True, text=True
    )
    assert finished.returncode != 0
    # The refusal comes before anything is created: no run directory is left behind.
    assert not (REPO_ROOT / "runs" / "specialist_explore" / REFUSED_RUN_NAME).exists()


def test_confirm_run_refuses_a_dev_seed(monkeypatch):
    # catches: the confirm path's test-seed check inverted or missing, so --confirm could
    # label an exploration seed as a confirm run.
    monkeypatch.setattr(
        sys, "argv",
        ["train_dmc.py", "--confirm", "--slug", "specialist", "--seed", str(DEV_SEED),
         "--actors", "1", "--updates", "1"],
    )
    with pytest.raises(SystemExit, match="test seed"):
        train_dmc.main()


def test_confirm_run_refuses_uncommitted_code(monkeypatch):
    # catches: the clean-commit check skipped, so a confirm could train on code no commit holds.
    def dirty_git_state():
        return "0123456789abcdef", True

    monkeypatch.setattr(train_dmc, "git_state", dirty_git_state)
    monkeypatch.setattr(
        sys, "argv",
        ["train_dmc.py", "--confirm", "--slug", "specialist", "--seed", "0",
         "--actors", "1", "--updates", "1"],
    )
    with pytest.raises(SystemExit, match="committed code"):
        train_dmc.main()


def test_train_script_passes_its_arm_flags_on():
    # A tiny real run through the script with every arm flag off the control, against a tiny
    # control run as its base. The arm's run name is left to the script, so the tag's place in
    # it is checked too.
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(REPO_ROOT / "src")
    runs_dir = REPO_ROOT / "runs" / "specialist_explore"
    # Left behind by an earlier failed run of this test, the directory would be refused.
    for old_run_dir in runs_dir.glob(f"*_seed{DEV_SEED}_{SCRIPT_ARM_TAG}"):
        shutil.rmtree(old_run_dir)
    shutil.rmtree(runs_dir / SCRIPT_BASE_RUN, ignore_errors=True)
    tiny_run = [
        sys.executable, str(REPO_ROOT / "scripts" / "train_dmc.py"),
        "--seed", str(DEV_SEED), "--actors", "1", "--updates", "1",
        "--samples-per-update", str(SMOKE_SAMPLES_PER_UPDATE),
    ]
    base_finished = subprocess.run(
        tiny_run + ["--run-name", SCRIPT_BASE_RUN],
        cwd=REPO_ROOT, env=environment, capture_output=True, text=True,
    )
    command = [
        sys.executable, str(REPO_ROOT / "scripts" / "train_dmc.py"),
        "--seed", str(DEV_SEED), "--actors", "1", "--updates", "1",
        "--samples-per-update", str(SMOKE_SAMPLES_PER_UPDATE),
        "--width", str(ARM_WIDTH), "--layers", str(ARM_HIDDEN_LAYERS),
        "--history-hidden", str(ARM_HISTORY_HIDDEN), "--lr", str(ARM_LEARNING_RATE),
        "--history-window", str(ARM_HISTORY_WINDOW),
        "--epsilon", "0.0", "--optimizer", "adam", "--heuristic-chair", "--head", "classifier",
        "--arm", SCRIPT_ARM_TAG, "--base-run", SCRIPT_BASE_RUN,
    ]
    finished = subprocess.run(
        command, cwd=REPO_ROOT, env=environment, capture_output=True, text=True
    )
    # Read everything the asserts need, then remove the run, so a failure leaves nothing behind.
    run_dirs = list(runs_dir.glob(f"*_seed{DEV_SEED}_{SCRIPT_ARM_TAG}"))
    config = None
    checkpoint_weights = None
    loaded_head = None
    if len(run_dirs) == 1:
        with open(run_dirs[0] / "config.json") as file:
            config = json.load(file)
        checkpoint_path = run_dirs[0] / f"checkpoint_{0:06d}.pt"
        checkpoint_weights = torch.load(checkpoint_path)
        # Evaluation rebuilds the net from the run's config; a wrong head fails to load.
        loaded_net, _ = load_checkpoint_net(checkpoint_path, config)
        loaded_head = loaded_net.head
    for run_dir in run_dirs:
        shutil.rmtree(run_dir)
    shutil.rmtree(runs_dir / SCRIPT_BASE_RUN, ignore_errors=True)

    assert base_finished.returncode == 0, base_finished.stderr
    assert finished.returncode == 0, finished.stderr
    # Exactly one run, its name ending in the tag.
    assert len(run_dirs) == 1
    assert config["arm"] == SCRIPT_ARM_TAG
    assert config["width"] == ARM_WIDTH
    assert config["hidden_layers"] == ARM_HIDDEN_LAYERS
    assert config["history_hidden"] == ARM_HISTORY_HIDDEN
    assert config["history_window"] == ARM_HISTORY_WINDOW
    assert config["learning_rate"] == ARM_LEARNING_RATE
    assert config["epsilon"] == 0.0
    assert config["optimizer"] == "adam"
    assert config["base_run"] == SCRIPT_BASE_RUN
    assert config["heuristic_chair"] is True
    assert config["head"] == HEAD_CLASSIFIER
    assert loaded_head == HEAD_CLASSIFIER
    # The net that was trained has the arm's size, not only the record of it.
    total = 0
    for weights in checkpoint_weights.values():
        total += weights.numel()
    assert total == ARM_CLASSIFIER_PARAMETER_COUNT


def test_arm_config_may_differ_from_its_base_only_where_named():
    base_config = {"seed": 20, "width": 1024, "learning_rate": 3e-4, "git_commit": "aaa"}
    # The depth arm on a re-based width-1024 net, run at a later commit. The commit differs
    # and is bookkeeping; the width differs too, which is a forgotten --width 1024.
    arm_config = {"seed": 20, "width": 512, "learning_rate": 3e-4, "git_commit": "bbb"}

    # Named: allowed. The commit is not named and must not stop the run.
    assert train_dmc.check_against_base(arm_config, base_config, {"width"}) is None

    # Not named: refused, and the message says which key.
    with pytest.raises(SystemExit) as refusal:
        train_dmc.check_against_base(arm_config, base_config, set())
    assert "width" in str(refusal.value)
    assert "git_commit" not in str(refusal.value)


# With a GPU the flag is valid and the script would start a real run, so there is nothing to
# refuse. The check is read when pytest collects the file, on the machine running the suite.
@pytest.mark.skipif(torch.cuda.is_available(), reason="this machine has a CUDA GPU")
def test_train_script_refuses_cuda_without_a_gpu():
    environment = dict(os.environ)
    environment["PYTHONPATH"] = str(REPO_ROOT / "src")
    command = [
        sys.executable, str(REPO_ROOT / "scripts" / "train_dmc.py"),
        "--seed", str(DEV_SEED), "--actors", "1", "--updates", "1",
        "--device", "cuda", "--run-name", NO_GPU_RUN_NAME,
    ]
    finished = subprocess.run(
        command, cwd=REPO_ROOT, env=environment, capture_output=True, text=True
    )
    run_dir = REPO_ROOT / "runs" / "specialist_explore" / NO_GPU_RUN_NAME
    # Read before the asserts and removed after them, so a failing run leaves nothing behind
    # to fail the next one with "run directory exists".
    run_dir_was_made = run_dir.exists()
    shutil.rmtree(run_dir, ignore_errors=True)

    assert finished.returncode != 0
    # The script's own message, not a crash from torch part-way into the run.
    assert "torch finds no CUDA GPU" in finished.stderr
    assert not run_dir_was_made


@needs_cuda
def test_gpu_update_gives_the_cpu_loss():
    samples, _trace = dealt_hand_samples()

    cpu_net = seeded_net()
    cpu_loss, _ = learner_step(cpu_net, control_optimizer(cpu_net), samples)

    # Same starting weights, moved to the GPU before the optimizer is built, as train does.
    gpu_net = seeded_net().to("cuda")
    gpu_loss, _ = learner_step(gpu_net, control_optimizer(gpu_net), samples)

    assert abs(gpu_loss - cpu_loss) <= DEVICE_LOSS_TOLERANCE
    # The update happened on the GPU: the net was not pulled back to the CPU to match the batch.
    for name, parameter in gpu_net.named_parameters():
        assert parameter.device.type == "cuda", name


@needs_cuda
def test_gpu_match_net_gives_the_cpu_values_and_loss():
    # catches: the blend or win's loss weight left on the CPU when the net moves to the GPU, or a GPU
    # loss that is not the CPU's. The plain net's gate above has neither a blend nor a loss weight.
    # The blend is uneven and the weight is not 1, so a setting lost on the way to the GPU shows.
    torch.manual_seed(DEV_SEED)
    cpu_net = QNet(head=HEAD_MATCH, match_blend=MATCH_ARM_BLEND)
    gpu_net = QNet(head=HEAD_MATCH, match_blend=MATCH_ARM_BLEND)
    gpu_net.load_state_dict(cpu_net.state_dict())
    # Moved before the optimizer is built, as train does.
    gpu_net.to("cuda")

    # One hand in the middle of a match, so the score inputs and all three targets are in use.
    rng = random.Random(DEV_SEED)
    state = new_hand(NUM_PLAYERS, rng)
    state.match_scores = list(UNEVEN_MATCH_SCORES)
    samples, _ = self_play_hand(state, cpu_net, EPSILON, rng)

    # The blended values the moves are picked by. The loss does not read the blend, so it cannot
    # show a wrong one. Read before the updates, while both nets still hold the same weights.
    net_inputs, _, _ = collate_samples(samples)
    gpu_inputs = []
    for tensor in net_inputs:
        gpu_inputs.append(tensor.to("cuda"))
    with torch.no_grad():
        cpu_values = cpu_net(*net_inputs)  # [B, 1]
        gpu_values = gpu_net(*gpu_inputs)
    assert torch.allclose(gpu_values.cpu(), cpu_values, rtol=0.0, atol=DEVICE_LOSS_TOLERANCE)

    cpu_loss, _ = learner_step(
        cpu_net, control_optimizer(cpu_net), samples, win_loss_weight=TEST_WIN_LOSS_WEIGHT
    )
    gpu_loss, _ = learner_step(
        gpu_net, control_optimizer(gpu_net), samples, win_loss_weight=TEST_WIN_LOSS_WEIGHT
    )
    assert abs(gpu_loss - cpu_loss) <= DEVICE_LOSS_TOLERANCE


@needs_cuda
def test_gpu_run_keeps_actors_and_checkpoints_on_the_cpu(tmp_path):
    q_net, actor_net = train(
        DEV_SEED,
        SMOKE_ACTORS,
        tmp_path,
        SMOKE_UPDATES,
        samples_per_update=SMOKE_SAMPLES_PER_UPDATE,
        checkpoint_every=SMOKE_UPDATES,
        device="cuda",
    )

    # Equation 13: the learner's weights are on the GPU; the actors' copy is on the CPU, still
    # in the shared memory the actor processes read, and holds the same numbers.
    learner_weights = q_net.state_dict()
    actor_weights = actor_net.state_dict()
    for name in learner_weights:
        assert learner_weights[name].device.type == "cuda", name
        assert actor_weights[name].device.type == "cpu", name
        assert actor_weights[name].is_shared(), name
        assert torch.equal(actor_weights[name], learner_weights[name].cpu()), name

    # Every checkpoint is held on the CPU, so it loads on the laptop. No map_location here:
    # torch.load then puts each tensor back where it was saved from, which is what is checked.
    for updates_done in (0, SMOKE_UPDATES):
        saved_weights = torch.load(tmp_path / f"checkpoint_{updates_done:06d}.pt")
        for name in saved_weights:
            assert saved_weights[name].device.type == "cpu", name

    # The last checkpoint holds the learner's weights. saved_weights is the last one loaded.
    for name in learner_weights:
        assert torch.equal(saved_weights[name], learner_weights[name].cpu()), name


def fast_flags(fast_actor, actor_hands=None, actor_devices=None):
    """The fast-actor part of a parsed train_dmc command line."""
    return argparse.Namespace(
        fast_actor=fast_actor, actor_hands=actor_hands, actor_devices=actor_devices
    )


def test_plain_arm_passes_against_a_base_made_before_the_fast_actor():
    # catches: a plain run writing fast_actor false, which a base with no such key would refuse.
    base_config = {"seed": 20, "actors": 24, "width": 512}
    entries, named_keys = train_dmc.fast_actor_settings(fast_flags(False))
    arm_config = {"seed": 20, "actors": 24, "width": 256}
    arm_config.update(entries)
    assert train_dmc.check_against_base(arm_config, base_config, {"width"} | named_keys) is None


def test_fast_actor_names_its_own_keys():
    # catches: --fast-actor not naming its keys (its default hands and devices refused), and
    # the guard going slack on a fast key that nothing named.
    base_config = {"seed": 20, "actors": 24}
    entries, named_keys = train_dmc.fast_actor_settings(fast_flags(True))
    fast_config = {"seed": 20, "actors": 16}
    fast_config.update(entries)
    assert fast_config["actor_hands"] == FAST_ACTOR_HANDS
    assert fast_config["actor_devices"] == ["cpu"]
    assert train_dmc.check_against_base(fast_config, base_config, {"actors"} | named_keys) is None

    with pytest.raises(SystemExit) as refusal:
        train_dmc.check_against_base(fast_config, base_config, {"actors"})
    assert "actor_hands" in str(refusal.value)


def test_actor_flags_need_fast_actor():
    # catches: --actor-hands given without --fast-actor and silently ignored by train.
    with pytest.raises(SystemExit):
        train_dmc.fast_actor_settings(fast_flags(False, actor_hands=8))


# Off the default pool size, so a size dropped on the way to train() shows.
SCRIPT_REUSE_POOL_SAMPLES = 5000
# The ramp length the ExIt command-line tests ask for; the script's default is no ramp.
SCRIPT_RAMP_UPDATES = 7


class TrainReached(Exception):
    """Raised by the stand-in train, so main stops once it has handed over its settings."""


def test_train_script_hands_its_flags_to_train(monkeypatch, tmp_path):
    # catches: the script writing a flag into config.json but handing train() the default, so
    # the run records the arm and trains the control.
    received = {}

    def recording_train(*args, **kwargs):
        received.update(kwargs)
        raise TrainReached

    # The run directory goes to a temporary folder, and train is replaced, so nothing trains.
    monkeypatch.setattr(train_dmc, "RUNS_ROOT", tmp_path)
    monkeypatch.setattr(train_dmc, "train", recording_train)
    monkeypatch.setattr(sys, "argv", [
        "train_dmc.py", "--seed", str(DEV_SEED), "--actors", "1", "--updates", "1",
        "--heuristic-chair", "--head", "classifier",
        "--reuse-updates", "1", "--reuse-pool-samples", str(SCRIPT_REUSE_POOL_SAMPLES),
    ])
    with pytest.raises(TrainReached):
        train_dmc.main()

    assert received["heuristic_chair"] is True
    assert received["head"] == HEAD_CLASSIFIER
    assert received["reuse_updates"] == 1
    assert received["reuse_pool_samples"] == SCRIPT_REUSE_POOL_SAMPLES


def test_train_script_takes_a_best_response_shape_from_its_start(monkeypatch, tmp_path):
    # catches: the script handing train() its own default sizes, window or head instead of the
    # start run's (train would then refuse, or load into the wrong shape); --best-response-of
    # or --start-from written into config.json but not handed to train().
    received = {}

    def recording_train(*args, **kwargs):
        received.update(kwargs)
        raise TrainReached

    start_folder = tmp_path / "start"
    start_folder.mkdir()
    start_config = {
        "width": ARM_WIDTH,
        "hidden_layers": ARM_HIDDEN_LAYERS,
        "history_hidden": ARM_HISTORY_HIDDEN,
        "history_window": ARM_HISTORY_WINDOW,
        "head": HEAD_CLASSIFIER,
    }
    checkpoint_path = start_folder / "checkpoint_000000.pt"
    with open(start_folder / "config.json", "w") as config_file:
        json.dump(start_config, config_file)

    monkeypatch.setattr(train_dmc, "RUNS_ROOT", tmp_path / "runs")
    monkeypatch.setattr(train_dmc, "train", recording_train)
    monkeypatch.setattr(sys, "argv", [
        "train_dmc.py", "--seed", str(DEV_SEED), "--actors", "1", "--updates", "1",
        "--best-response-of", FIXED_POLICY_HEURISTIC, "--start-from", str(checkpoint_path),
    ])
    with pytest.raises(TrainReached):
        train_dmc.main()

    assert received["fixed_policy"] == FIXED_POLICY_HEURISTIC
    assert received["start_checkpoint"] == str(checkpoint_path.resolve())
    assert received["width"] == ARM_WIDTH
    assert received["hidden_layers"] == ARM_HIDDEN_LAYERS
    assert received["history_hidden"] == ARM_HISTORY_HIDDEN
    assert received["history_window"] == ARM_HISTORY_WINDOW
    assert received["head"] == HEAD_CLASSIFIER


def test_train_script_continues_only_with_a_saved_optimizer(monkeypatch, tmp_path):
    # catches: a run asked to continue that quietly starts the optimizer fresh, because its file is
    #   missing or because the flag is never handed to train().
    received = {}

    def recording_train(*args, **kwargs):
        received.update(kwargs)
        raise TrainReached

    start_folder = tmp_path / "start"
    start_folder.mkdir()
    checkpoint_path, _ = save_start_checkpoint(start_folder, CONTROL_NET_CONFIG)
    runs_root = tmp_path / "runs"
    monkeypatch.setattr(train_dmc, "RUNS_ROOT", runs_root)
    monkeypatch.setattr(train_dmc, "train", recording_train)
    monkeypatch.setattr(sys, "argv", [
        "train_dmc.py", "--seed", str(DEV_SEED), "--actors", "1", "--updates", "1",
        "--best-response-of", FIXED_POLICY_HEURISTIC, "--start-from", str(checkpoint_path),
        "--continue-optimizer",
    ])
    # The start folder holds a net but no optimizer file.
    with pytest.raises(SystemExit, match="optimizer"):
        train_dmc.main()
    assert not runs_root.exists()

    optimizer_name = checkpoint_path.name.replace("checkpoint", "optimizer")
    (start_folder / optimizer_name).write_bytes(b"")
    with pytest.raises(TrainReached):
        train_dmc.main()
    assert received["continue_optimizer"] is True


def script_run(
    monkeypatch,
    tmp_path,
    run_name,
    flags,
    slug=train_dmc.DEFAULT_SLUG,
    optimizer_words=("--optimizer", "adam"),
):
    """
    Runs the training script's main() up to the point where it would start training.
    run_name: the run's directory name under tmp_path. flags: list of words, the command line
      after the settings every run here shares. slug: the run goes under runs/<slug>/.
    optimizer_words: the optimizer flag; () leaves the script's own choice.
    Returns (config, settings): the config.json the script wrote, and the keyword settings it
      handed to train. A refusal by the script (SystemExit) is passed on.
    """
    settings = {}

    def recording_train(*args, **kwargs):
        settings.update(kwargs)
        raise TrainReached

    monkeypatch.setattr(train_dmc, "RUNS_ROOT", tmp_path)
    monkeypatch.setattr(train_dmc, "train", recording_train)
    shared_words = [
        "train_dmc.py", "--actors", "1", "--updates", "1",
        "--run-name", run_name, "--slug", slug, *optimizer_words,
    ]
    monkeypatch.setattr(sys, "argv", shared_words + flags)
    with pytest.raises(TrainReached):
        train_dmc.main()
    run_dir = train_dmc.slug_runs_dir(slug) / run_name
    with open(run_dir / "config.json") as config_file:
        config = json.load(config_file)
    return config, settings


def test_base_run_is_read_from_the_slug_named(monkeypatch, tmp_path):
    # catches: --base-slug ignored, so the arm is checked against a run of its own stage. Both
    # slugs hold a "base-net", and only the specialist one has the arm's width: the arm is accepted
    # against it, and refused against the other.
    base_slug = "specialist"
    arm_slug = "generalist_explore"
    seed_words = ["--seed", str(DEV_SEED)]
    script_run(monkeypatch, tmp_path, "base-net",
               seed_words + ["--width", str(ARM_WIDTH)], slug=base_slug)
    script_run(monkeypatch, tmp_path, "base-net", seed_words, slug=arm_slug)
    base_dir = train_dmc.slug_runs_dir(base_slug) / "base-net"
    arm_words = [
        "--seed", str(DEV_SEED), "--start-from", str(base_dir / "checkpoint_000001.pt"),
        "--arm", "from-base", "--base-run", "base-net",
    ]

    config, _ = script_run(
        monkeypatch, tmp_path, "arm", arm_words + ["--base-slug", base_slug], slug=arm_slug
    )
    assert config["base_slug"] == base_slug
    with pytest.raises(SystemExit, match="width"):
        script_run(monkeypatch, tmp_path, "arm-refused", arm_words, slug=arm_slug)


def test_script_records_and_trains_the_players_asked_for(monkeypatch, tmp_path):
    # catches: a config that says mixed while train is told 4p1d; a 4p1d config that no longer
    # matches the runs made before --players existed, which recorded the number 4.
    seed_words = ["--seed", str(DEV_SEED)]
    mixed_config, mixed_settings = script_run(
        monkeypatch, tmp_path, "mixed", seed_words + ["--players", "mixed"]
    )
    assert mixed_config["players"] == "mixed"
    assert mixed_settings["mixed_configs"] is True

    default_config, default_settings = script_run(monkeypatch, tmp_path, "default", seed_words)
    assert default_config["players"] == NUM_PLAYERS
    assert default_settings["mixed_configs"] is False


def test_script_refuses_mixed_players_with_the_4p1d_arms(monkeypatch, tmp_path):
    # catches: an arm built for 4p1d let through on all six configs, or refused only after its run
    # folder was made.
    # A saved net for the arms that start from one.
    script_run(monkeypatch, tmp_path, "start-net", ["--seed", str(DEV_SEED)])
    start_dir = train_dmc.slug_runs_dir(train_dmc.DEFAULT_SLUG) / "start-net"
    start_words = ["--start-from", str(start_dir / "checkpoint_000001.pt")]
    tag_words = ["--arm", "refused", "--base-run", "start-net"]

    # Committed code, so the confirm line gets past the check for uncommitted changes.
    def committed_git_state():
        return "0123456789abcdef", False

    monkeypatch.setattr(train_dmc, "git_state", committed_git_state)

    refused_lines = [
        ["--seed", str(DEV_SEED), "--heuristic-chair"],
        ["--seed", str(DEV_SEED), "--best-response-of", FIXED_POLICY_GREEDY] + start_words,
        ["--seed", str(DEV_SEED), "--oracle-group", "2s"],
        ["--seed", str(DEV_SEED), "--exit-arm"] + tag_words,
        ["--seed", str(DEV_SEED), "--match-blend", "1", "0", "0"] + tag_words,
        ["--seed", str(REFUSED_SEED), "--confirm"],
    ]
    for flags in refused_lines:
        with pytest.raises(SystemExit) as refusal:
            script_run(
                monkeypatch, tmp_path, "refused", flags + ["--players", "mixed"],
                slug=train_dmc.CONFIRM_SLUG,
            )
        assert "--players mixed" in str(refusal.value), flags
        assert not (train_dmc.slug_runs_dir(train_dmc.CONFIRM_SLUG) / "refused").exists()


def test_script_takes_a_long_run_and_still_refuses_a_fast_best_response(monkeypatch, tmp_path):
    # catches: the long run's own flags refused, or one of them lost on the way to train; the
    # fast actor let through for a best response, whose frozen seats it cannot play.
    script_run(monkeypatch, tmp_path, "start-net", ["--seed", str(DEV_SEED)])
    start_dir = train_dmc.slug_runs_dir(train_dmc.DEFAULT_SLUG) / "start-net"
    start_path = start_dir / "checkpoint_000001.pt"
    fast_words = ["--seed", str(DEV_SEED), "--start-from", str(start_path), "--fast-actor"]

    _, settings = script_run(
        monkeypatch, tmp_path, "long-run",
        fast_words + ["--players", "mixed", "--arm", "from-net", "--base-run", "start-net"],
    )
    assert settings["fast_actor"] is True
    assert settings["mixed_configs"] is True
    assert settings["start_checkpoint"] == str(start_path.resolve())

    with pytest.raises(SystemExit, match="--best-response-of"):
        script_run(
            monkeypatch, tmp_path, "refused", fast_words + ["--best-response-of", "greedy"]
        )


def transformer_script_run(monkeypatch, tmp_path, run_name, flags):
    """script_run on a dev seed, with no optimizer named, so --net picks it."""
    seed_words = ["--seed", str(DEV_SEED)]
    return script_run(
        monkeypatch, tmp_path, run_name, seed_words + flags, optimizer_words=()
    )


def shape_in(config):
    """The transformer sizes a config.json names, as train takes them."""
    shape = {}
    for key in TRANSFORMER_SHAPE_KEYS:
        shape[key] = config[key]
    return shape


def test_net_transformer_brings_its_agreed_start_settings(monkeypatch, tmp_path):
    # catches: a transformer that trains on one of the MLP's settings; a setting in the config that
    # train was not given; an MLP config with new keys, which no longer matches its base run.
    config, settings = transformer_script_run(
        monkeypatch, tmp_path, "transformer", ["--net", "transformer"]
    )
    # Written out here, not imported, so a changed constant fails the test.
    agreed_settings = {
        "net": "transformer",
        "width": 128,
        "num_layers": 4,
        "num_heads": 4,
        "feed_forward_width": 512,
        "q_head_width": 512,
        "history_window": 15,
        "learning_rate": 1e-4,
        "optimizer": "adamw",
        "weight_decay": 0.01,
        "max_grad_norm": 1.0,
        "ramp_updates": 1000,
        "samples_per_backward": 400,
        "half_precision_blocks": True,
    }
    for key, value in agreed_settings.items():
        assert config[key] == value, key
    # The MLP's hidden layers and LSTM are not in this net, so its config does not name them.
    assert "hidden_layers" not in config
    assert "history_hidden" not in config

    assert settings["transformer_shape"] == shape_in(config)
    for key in agreed_settings:
        if key != "net" and key not in TRANSFORMER_SHAPE_KEYS:
            assert settings[key] == config[key], key

    mlp_config, mlp_settings = transformer_script_run(monkeypatch, tmp_path, "mlp", [])
    assert mlp_config["max_grad_norm"] == MAX_GRAD_NORM
    new_keys = {"net", "weight_decay", "samples_per_backward", "ramp_updates"}
    new_keys.add("half_precision_blocks")
    new_keys |= set(TRANSFORMER_SHAPE_KEYS) - {"width"}
    assert new_keys.isdisjoint(mlp_config)
    assert mlp_settings["transformer_shape"] is None


def test_every_transformer_flag_reaches_the_config_and_train(monkeypatch, tmp_path):
    # catches: a flag that is read and then dropped, so an arm trains the base run's setting under
    # its own name. Every value is off the transformer's own default.
    typed_settings = {
        "--width": ("width", 256),
        "--num-layers": ("num_layers", 8),
        "--num-heads": ("num_heads", 2),
        "--feed-forward-width": ("feed_forward_width", 256),
        "--q-head-width": ("q_head_width", 1024),
        "--history-window": ("history_window", 30),
        "--lr": ("learning_rate", 3e-4),
        "--weight-decay": ("weight_decay", 0.1),
        "--max-grad-norm": ("max_grad_norm", 10.0),
        "--ramp-updates": ("ramp_updates", 300),
        "--samples-per-backward": ("samples_per_backward", 200),
    }
    flags = ["--net", "transformer"]
    for flag, (_, value) in typed_settings.items():
        flags += [flag, str(value)]
    # An on/off flag takes no value.
    flags.append("--no-half-precision-blocks")
    typed_settings["--no-half-precision-blocks"] = ("half_precision_blocks", False)
    config, settings = transformer_script_run(monkeypatch, tmp_path, "typed", flags)
    for flag, (key, value) in typed_settings.items():
        assert config[key] == value, flag
        if key not in TRANSFORMER_SHAPE_KEYS:
            assert settings[key] == value, flag
    assert settings["transformer_shape"] == shape_in(config)


def test_move_attention_is_saved_and_kept_when_training_goes_on(monkeypatch, tmp_path):
    # catches: the flag read and then dropped, so base trains under the arm's name; a saved net or
    # a continued arm built without the part; the key in other transformers' configs, which would
    # no longer match their base runs.
    plain_config, plain_settings = transformer_script_run(
        monkeypatch, tmp_path, "plain", ["--net", "transformer"]
    )
    assert "move_attention" not in plain_config
    assert build_net(plain_config)[0].move_attention is None
    assert "move_attention" not in plain_settings["transformer_shape"]

    config, settings = transformer_script_run(
        monkeypatch, tmp_path, "first", ["--net", "transformer", "--move-attention"]
    )
    assert config["move_attention"] is True
    assert settings["transformer_shape"]["move_attention"] is True
    assert build_net(config)[0].move_attention is not None

    first_dir = train_dmc.slug_runs_dir(train_dmc.DEFAULT_SLUG) / "first"
    (first_dir / "optimizer_000001.pt").write_bytes(b"")
    continue_words = [
        "--start-from", str(first_dir / "checkpoint_000001.pt"), "--continue-optimizer",
        "--arm", "on", "--base-run", "first", "--ramp-updates", "0",
    ]
    config, settings = transformer_script_run(monkeypatch, tmp_path, "on", continue_words)
    assert config["move_attention"] is True
    assert settings["transformer_shape"]["move_attention"] is True


def test_script_refuses_a_flag_or_arm_the_net_cannot_take(monkeypatch, tmp_path):
    # catches: a flag of the other net ignored in silence; an arm built on the MLP started with a
    # transformer; a decay the optimizer would not apply.
    # A saved net for the arms that start from one.
    transformer_script_run(monkeypatch, tmp_path, "start-net", [])
    start_dir = train_dmc.slug_runs_dir(train_dmc.DEFAULT_SLUG) / "start-net"
    start_words = ["--start-from", str(start_dir / "checkpoint_000001.pt")]
    tag_words = ["--arm", "refused", "--base-run", "start-net"]
    transformer_words = ["--net", "transformer"]
    # Each line, and a word its refusal must hold, so it is not refused for another reason.
    refused_lines = [
        (transformer_words + ["--layers", "4"], "--layers"),
        (transformer_words + ["--history-hidden", "64"], "--history-hidden"),
        (transformer_words + ["--head", "classifier"], "a transformer"),
        (transformer_words + ["--match-blend", "1", "0", "0"] + tag_words, "a transformer"),
        (transformer_words + ["--oracle-group", "2s"], "a transformer"),
        (transformer_words + ["--exit-arm"] + tag_words, "a transformer"),
        (transformer_words + ["--heuristic-chair"], "a transformer"),
        (transformer_words + ["--best-response-of", "greedy"] + start_words, "--net"),
        (transformer_words + ["--num-heads", "3"], "3 heads"),
        (transformer_words + ["--optimizer", "adam"], "--weight-decay"),
        (transformer_words + ["--max-grad-norm", "0"], "--max-grad-norm"),
        (["--num-layers", "2"], "--num-layers"),
        (["--move-attention"], "--move-attention"),
        (["--half-precision-blocks"], "--half-precision-blocks"),
        (["--no-half-precision-blocks"], "--no-half-precision-blocks"),
        (["--weight-decay", "0.01"], "--weight-decay"),
        (["--optimizer", "adamw"], "--weight-decay"),
    ]
    for flags, expected_words in refused_lines:
        with pytest.raises(SystemExit) as refusal:
            transformer_script_run(monkeypatch, tmp_path, "refused", flags)
        assert expected_words in str(refusal.value), flags
        assert not (start_dir.parent / "refused").exists()


def test_a_transformer_arm_trains_on_as_it_was(monkeypatch, tmp_path):
    # catches: an arm that goes on at the start settings instead of its own; a second warmup; the
    # base check refusing the continued arm; a new decay or shape let through.
    arm_words = ["--net", "transformer", "--num-layers", "2", "--lr", "3e-4",
                 "--weight-decay", "0.1", "--history-window", "30"]
    first_config, _ = transformer_script_run(monkeypatch, tmp_path, "first", arm_words)
    first_dir = train_dmc.slug_runs_dir(train_dmc.DEFAULT_SLUG) / "first"
    (first_dir / "optimizer_000001.pt").write_bytes(b"")
    no_ramp_words = ["--ramp-updates", "0"]
    continue_words = [
        "--start-from", str(first_dir / "checkpoint_000001.pt"), "--continue-optimizer",
        "--arm", "on", "--base-run", "first",
    ]
    # The base run had a warmup and this one has none, so the base check wants that said.
    with pytest.raises(SystemExit, match="ramp_updates"):
        transformer_script_run(monkeypatch, tmp_path, "refused", continue_words)
    continue_words += no_ramp_words

    config, settings = transformer_script_run(monkeypatch, tmp_path, "on", continue_words)
    assert settings["transformer_shape"] == shape_in(first_config)
    assert settings["continue_optimizer"] is True
    assert settings["ramp_updates"] == 0
    kept_keys = ("history_window", "learning_rate", "optimizer", "weight_decay", "max_grad_norm",
                 "samples_per_backward")
    for key in kept_keys:
        assert config[key] == first_config[key], key
        assert settings[key] == first_config[key], key

    for changed_words in (["--weight-decay", "0.01"], ["--num-heads", "2"]):
        with pytest.raises(SystemExit, match=changed_words[0]):
            transformer_script_run(
                monkeypatch, tmp_path, "refused", continue_words + changed_words
            )


def exit_pair_flags():
    """The flags the ExIt arm and its control share: a saved start net, the ramp, one seed."""
    start_run_dir = train_dmc.slug_runs_dir(train_dmc.DEFAULT_SLUG) / "start-net"
    return [
        "--seed", str(DEV_SEED + 1),
        "--start-from", str(start_run_dir / "checkpoint_000001.pt"),
        "--ramp-updates", str(SCRIPT_RAMP_UPDATES),
    ]


def test_exit_arm_and_its_control_differ_only_in_exit(monkeypatch, tmp_path):
    # catches: the arm and its control differing in anything but ExIt; the start net, the ramp or
    # the ExIt switch saved in config.json but not handed to train; ExIt's settings not saved;
    # the net's shape taken from the script's defaults instead of the start net's run.
    start_config, _ = script_run(
        monkeypatch, tmp_path, "start-net",
        ["--seed", str(DEV_SEED), "--width", str(ARM_WIDTH)],
    )
    pair_flags = exit_pair_flags()
    control_config, control_settings = script_run(
        monkeypatch, tmp_path, "control",
        pair_flags + ["--arm", "exit-control", "--base-run", "start-net"],
    )
    exit_config, exit_settings = script_run(
        monkeypatch, tmp_path, "exit",
        pair_flags + ["--exit-arm", "--arm", "exit", "--base-run", "control"],
    )

    # What the two runs train with: the same start net, ramp and shape, and ExIt in one only.
    start_checkpoint = pair_flags[pair_flags.index("--start-from") + 1]
    assert control_settings["start_checkpoint"] == str(Path(start_checkpoint).resolve())
    assert control_settings["fixed_policy"] is None
    assert control_settings["ramp_updates"] == SCRIPT_RAMP_UPDATES
    assert control_settings["width"] == start_config["width"] == ARM_WIDTH
    assert control_settings["exit_arm"] is False
    assert exit_settings["exit_arm"] is True
    exit_settings["exit_arm"] = False
    assert exit_settings == control_settings

    # What the two records say.
    exit_only = {}
    for key in exit_config:
        if key not in control_config:
            exit_only[key] = exit_config[key]
        elif key not in ("arm", "base_run"):
            assert exit_config[key] == control_config[key], key
    assert exit_only == {
        "exit_arm": True,
        "exit_max_unseen": 25,
        "exit_close_gap": 0.098,
        "exit_top_moves": 3,
        "exit_play_out_chance": 0.11,
    }


def test_script_refuses_an_exit_arm_unlike_its_control(monkeypatch, tmp_path):
    # catches: a mistyped setting let through because its flag is on the command line, which is
    # enough for every other arm; a start net with neither --best-response-of nor --arm, which
    # is most likely a best response with a flag forgotten; an ExIt run with no arm name, which
    # would never be checked against a control.
    script_run(
        monkeypatch, tmp_path, "start-net", ["--seed", str(DEV_SEED), "--width", str(ARM_WIDTH)]
    )
    pair_flags = exit_pair_flags()
    script_run(
        monkeypatch, tmp_path, "control",
        pair_flags + ["--arm", "exit-control", "--base-run", "start-net"],
    )

    # The last --ramp-updates on the line is the one argparse keeps.
    with pytest.raises(SystemExit) as refusal:
        script_run(
            monkeypatch, tmp_path, "exit",
            pair_flags + ["--exit-arm", "--arm", "exit", "--base-run", "control"]
            + ["--ramp-updates", str(SCRIPT_RAMP_UPDATES + 1)],
        )
    assert "ramp_updates" in str(refusal.value)

    with pytest.raises(SystemExit) as refusal:
        script_run(monkeypatch, tmp_path, "no-tag", pair_flags)
    assert "--arm" in str(refusal.value)

    # With no start net the rule above does not apply, so ExIt has its own.
    with pytest.raises(SystemExit) as refusal:
        script_run(monkeypatch, tmp_path, "exit-no-tag", ["--seed", str(DEV_SEED), "--exit-arm"])
    assert "--exit-arm needs --arm" in str(refusal.value)


def run_start_net_and_control(monkeypatch, tmp_path):
    """
    Makes the two runs a match arm needs: a plain start net, and the control that carries on from it.
    Returns (config, settings, pair_flags): the control's, and the flags its arm must repeat.
    """
    script_run(
        monkeypatch, tmp_path, "start-net", ["--seed", str(DEV_SEED), "--width", str(ARM_WIDTH)]
    )
    pair_flags = exit_pair_flags()
    config, settings = script_run(
        monkeypatch, tmp_path, "control",
        pair_flags + ["--arm", "exit-control", "--base-run", "start-net"],
    )
    return config, settings, pair_flags


def test_match_arm_and_its_control_differ_only_in_the_match_settings(monkeypatch, tmp_path):
    # catches: the arm and its control differing in anything else; the match head, the blend or
    # win's weight saved in config.json but not handed to train; a control's config that changed.
    control_config, control_settings, pair_flags = run_start_net_and_control(monkeypatch, tmp_path)
    match_flags = pair_flags + ["--match-blend", "1/2", "0", "1/2", "--base-run", "control"]
    match_config, match_settings = script_run(
        monkeypatch, tmp_path, "match", match_flags + ["--arm", "match", "--win-loss-weight", "0.7"]
    )

    # What the two runs train with.
    match_only = {"head": HEAD_MATCH, "match_blend": [0.5, 0.0, 0.5], "win_loss_weight": 0.7}
    for name in match_only:
        assert match_settings[name] == match_only[name]
        match_settings[name] = control_settings[name]
    assert match_settings == control_settings
    assert control_settings["head"] == HEAD_MSE
    assert control_settings["match_blend"] is None

    # What the two records say. The control's has no match keys at all, like the runs made before
    # match arms existed.
    recorded_only = {}
    for key in match_config:
        if key not in control_config:
            recorded_only[key] = match_config[key]
        elif key not in ("arm", "base_run"):
            assert match_config[key] == control_config[key], key
    assert recorded_only == match_only

    # With no --win-loss-weight the record still says which weight was used.
    default_config, default_settings = script_run(
        monkeypatch, tmp_path, "match-default", match_flags + ["--arm", "match-default"]
    )
    assert default_config["win_loss_weight"] == default_settings["win_loss_weight"] == 1.0


def test_script_refuses_a_bad_match_arm(monkeypatch, tmp_path):
    # catches: a mistyped setting let through because its flag is on the command line; a blend that
    # is negative or does not add up to 1; a win weight that would do nothing, or stop win from
    # learning; an arm with no name, which would never be checked against a control; a start net a
    # match net cannot take over; two arms in one run.
    _, _, pair_flags = run_start_net_and_control(monkeypatch, tmp_path)
    # A saved classifier net to start from.
    script_run(
        monkeypatch, tmp_path, "classifier-net",
        ["--seed", str(DEV_SEED), "--width", str(ARM_WIDTH), "--head", "classifier"],
    )
    classifier_run_dir = train_dmc.slug_runs_dir(train_dmc.DEFAULT_SLUG) / "classifier-net"
    classifier_start = ["--start-from", str(classifier_run_dir / "checkpoint_000001.pt")]
    arm_flags = pair_flags + ["--arm", "match", "--base-run", "control"]
    good_blend = ["--match-blend", "1/2", "0", "1/2"]

    # The last flag of a kind on the line is the one argparse keeps.
    refused_lines = [
        (arm_flags + good_blend + ["--ramp-updates", str(SCRIPT_RAMP_UPDATES + 1)], "ramp_updates"),
        (arm_flags + good_blend + ["--samples-per-update", "64"], "samples_per_update"),
        (arm_flags + ["--match-blend", "1/2", "0", "1/3"], "add up to 1"),
        (arm_flags + ["--match-blend", "3/2", "-0.5", "0"], "negative"),
        (arm_flags + ["--win-loss-weight", "0.7"], "needs --match-blend"),
        (arm_flags + good_blend + ["--win-loss-weight", "0"], "above 0"),
        (["--seed", str(DEV_SEED)] + good_blend, "--match-blend needs --arm"),
        (arm_flags + good_blend + classifier_start, "plain net"),
        (arm_flags + good_blend + ["--exit-arm"], "separate arms"),
        (arm_flags + good_blend + ["--best-response-of", FIXED_POLICY_GREEDY], "plain self-play"),
    ]
    for line_index, (flags, reason) in enumerate(refused_lines):
        run_name = f"refused-{line_index}"
        with pytest.raises(SystemExit) as refusal:
            script_run(monkeypatch, tmp_path, run_name, flags)
        assert reason in str(refusal.value), flags
        # Refused before anything starts: no run directory was made.
        assert not (train_dmc.slug_runs_dir(train_dmc.DEFAULT_SLUG) / run_name).exists()


def test_reuse_pool_keeps_the_newest_samples():
    # catches: the oldest sample never overwritten once full, or the slot going round wrong.
    pool = ReusePool(capacity=3)
    pool.add([0, 1, 2, 3, 4])
    assert sorted(pool.samples) == [2, 3, 4]
    pool.add([5])
    assert sorted(pool.samples) == [3, 4, 5]


def test_reuse_pool_draws_only_samples_it_holds():
    # catches: a draw over the whole capacity before the pool is full (empty or missing slots).
    pool = ReusePool(capacity=10)
    pool.add(["a", "b", "c"])
    drawn = pool.draw(100, random.Random(0))
    assert len(drawn) == 100
    assert set(drawn) <= {"a", "b", "c"}


def test_train_reuse_adds_pool_updates_and_counts_fresh_samples(tmp_path, monkeypatch):
    # catches: reused samples counted in samples_total (shifts every plot by samples and the
    #   checkpoint names); the extra update skipped or made more than once per fresh batch.
    # catches: reuse drawing only from the latest fresh batch instead of the pool: at update 2
    #   a pool of 2 batches gives each draw a 1 in 2 chance of an older sample, so all 256
    #   draws missing batch 1 has odds of 2^-256.
    learner_batches = []

    def recording_learner_step(q_net, optimizer, samples, **settings):
        learner_batches.append(samples)
        return 1.0, 2.0

    monkeypatch.setattr("stacker.dmc.learner_step", recording_learner_step)
    train(
        DEV_SEED,
        SMOKE_ACTORS,
        tmp_path,
        SMOKE_UPDATES,
        samples_per_update=SMOKE_SAMPLES_PER_UPDATE,
        checkpoint_every=SMOKE_UPDATES,
        reuse_updates=1,
    )
    log_lines = []
    with open(tmp_path / "log.jsonl") as log_file:
        for line in log_file:
            log_lines.append(json.loads(line))

    # One fresh and one reused batch per update, in that order.
    assert len(learner_batches) == 2 * SMOKE_UPDATES
    assert log_lines[-1]["samples_total"] == SMOKE_UPDATES * SMOKE_SAMPLES_PER_UPDATE
    assert log_lines[-1]["reuse_loss"] == 1.0
    assert log_lines[-1]["reuse_gradient_norm"] == 2.0

    # The pool holds the very sample objects trained on, so identity says where a draw came from.
    first_fresh_ids = set()
    for sample in learner_batches[0]:
        first_fresh_ids.add(id(sample))
    second_reuse_batch = learner_batches[3]
    from_first_batch = 0
    for sample in second_reuse_batch:
        if id(sample) in first_fresh_ids:
            from_first_batch += 1
    assert from_first_batch > 0


def test_br_loss_scale_bound_holds_on_both_sides():
    """
    Gate 3's rule (decision log 2026-12-02): the BR's first loss is within 2× of θ₀'s late loss.
    catches: a one-sided check, which would pass a loss collapsed to near zero.
    """
    assert br_loss_scale.loss_scale_passes(1.9)
    assert not br_loss_scale.loss_scale_passes(2.1)
    assert not br_loss_scale.loss_scale_passes(0.4)


def test_frozen_net_stays_bit_identical_while_the_best_response_learns(tmp_path):
    """
    Gate 6 (stage plan specialist, stage 2; decision log 2026-12-02): the three frozen seats are a
    fixed target, so FROZEN_GATE_HANDS hands of best-response play and updates leave their net,
    and the θ₀ file, unchanged. Runs in one process, the agent built as an actor builds it.
    catches: the frozen net sharing weight tensors with the learner, the optimizer stepping the
    frozen weights, or anything writing to the θ₀ file.
    """
    checkpoint_path, _ = save_start_checkpoint(tmp_path, CONTROL_NET_CONFIG)
    file_bytes_before = checkpoint_path.read_bytes()

    # The opponents, as an actor builds them; checkpoint_agent's net is the partial's first
    # bound argument.
    frozen_agent = fixed_policy_agent(str(checkpoint_path))
    frozen_net = frozen_agent.args[0]
    # catches: the frozen net left in private memory, so each actor process gets its own copy
    # and the copies crowd each other out of the shared L3 cache (2026-11-12 finding).
    for parameter in frozen_net.parameters():
        assert parameter.is_shared()

    # The learner starts from the same θ₀ with its own optimizer, as train does.
    learner_net, learner_window = load_checkpoint_net(checkpoint_path, CONTROL_NET_CONFIG)
    optimizer = build_optimizer(learner_net, learning_rate=FROZEN_GATE_LEARNING_RATE)

    for hand_index in range(FROZEN_GATE_HANDS):
        hand_rng = random.Random(hand_stream_name(DEV_SEED, 0, hand_index))
        state = new_hand(NUM_PLAYERS, hand_rng)
        # Every seat but the learning one is frozen, the seat drawn after the deal (actor_loop).
        learning_seat = draw_chair_seat(hand_rng, NUM_PLAYERS)
        frozen_seats = []
        for seat in range(NUM_PLAYERS):
            if seat != learning_seat:
                frozen_seats.append(seat)
        samples, _ = self_play_hand(
            state,
            learner_net,
            BR_GATE_EPSILON,
            hand_rng,
            learner_window,
            tuple(frozen_seats),
            frozen_agent,
        )
        learner_step(learner_net, optimizer, samples)

    # A fresh load is θ₀ as it was written, so the frozen net must still equal it bit for bit.
    theta_zero, _ = load_checkpoint_net(checkpoint_path, CONTROL_NET_CONFIG)
    assert same_weights(frozen_net, theta_zero)
    assert checkpoint_path.read_bytes() == file_bytes_before
    # Without this the test passes for a learner that never moved.
    assert not same_weights(learner_net, theta_zero)
