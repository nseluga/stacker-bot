"""
The M3 Deep Monte-Carlo training loop (architecture plan §6; spec in
docs/stage-plans/specialist_explore.md, stage 3, equations 6-12).

Actors play hands against themselves with the Q-net and store one sample per decision; a learner
fits the net so that the Q of each action played matches the score the hand really gave. The
pieces, in build order:

- The pick: choose_action selects a seat's play. Mostly it takes the action the net scores
  highest; with a small probability epsilon it takes a random one, so the net also sees plays it
  currently rates low (epsilon-greedy). choose_action_with_scores is the same pick, and also
  returns the net's scores for a caller that needs them.
- The batched pick: batched_choices scores many decisions in one net call and takes each
  one's best legal action; choose_actions_batched adds the exploring picks, drawing from each
  hand's rng exactly as choose_action does, so the fast actor plays the same hands.
- The close late choices: moves_to_play_out names the other moves worth trying at a choice the net
  finds close, for the expert iteration (ExIt) arm (stage plan specialist_arms, step 2).
  extra_rows_at_choice plays those moves to the end at a random share of such choices and makes
  one more sample of each. self_play_hand calls it when it is given exit_rng, which actor_loop
  makes for every hand of a run with exit_arm on.
- The samples: self_play_hand plays one hand with the net in every seat and records each
  decision. A decision's training target is the score its seat got when the hand ended (the
  Monte-Carlo return), so the targets are filled in only after the hand is over.
- The lockstep hands: advance_slots moves every hand an actor holds (a HandSlot each) one
  decision with one choose_actions_batched call, and returns the samples of the hands that end.
- The batch: collate_samples stacks samples into the tensors the net and the loss take.
- The reuse pool: ReusePool keeps the most recent samples so the learner can train on them
  again (set 12, sample reuse); draw takes a random batch from it.
- The update: learner_step changes the weights once, so that the Q of each action played moves
  toward the score its hand gave. The size of one change is capped (gradient clipping).
- The loop, one process: train_one_process alternates the two, playing hands until a batch of
  samples is full and then updating. One seed replays it exactly.
- The loop, many processes: actor_loop is what one actor process runs. It plays hands with a
  net it shares with the learner and sends each hand's samples to the learner through a queue.
  For a best response (stage plan specialist, stage 2) it plays one learning seat per hand and
  the other three with a frozen policy that fixed_policy_agent builds.
  train starts the actors, cuts batches from the queue, updates, and after every update copies
  the new weights into the shared net. It writes a log line per update and saves checkpoints.
- The learning-rate ramp: ramped_learning_rate gives the step size of one update. A run that
  starts from a saved net begins with small steps and grows them to full size; train sets it.
- The fast actor: fast_actor_loop is what one fast actor process runs. It keeps many hands in
  play on its own net (copied from the learner's every update) and queues each finished hand.
- The weight copy for actors with their own net (the fast actor): make_shared_nets builds one
  net per GPU that the learner writes into with write_weights after each update; an actor
  copies the one on its GPU into its own net with refresh_private_net, and a version counter
  tells it whether the copy it made is whole.
"""

import copy
import functools
import json
import math
import random
import time
from pathlib import Path

import numpy as np
import torch

from stacker.agents import greedy_agent, random_agent
from stacker.decision_table import replay_moves
from stacker.encode import (
    HISTORY_WINDOW,
    MIN_PLAYERS,
    STATE_PLAYERS,
    encode_decision,
    unseen_cards,
)
from stacker.game import apply_action, legal_actions, new_hand, observe, play_out, points
from stacker.heuristic import heuristic_agent
from stacker.match_model import (
    POINTS_TO_WIN,
    SCORE_CAP,
    START_SCORES,
    final_win_shares,
    match_elo_table,
    match_targets,
    match_win_table,
    scores_after_hand,
)
from stacker.oracle import NO_ORACLE, oracle_dim_of, oracle_owner_block, oracle_ranks_of
from stacker.sealed import config_name
from stacker.net import (
    DEFAULT_HIDDEN_LAYERS,
    DEFAULT_HISTORY_HIDDEN,
    DEFAULT_MLP_WIDTH,
    DEFAULT_WIN_LOSS_WEIGHT,
    HEAD_CLASSIFIER,
    HEAD_MATCH,
    HEAD_MSE,
    QNet,
    collate_decisions,
    load_plain_weights,
    match_loss,
    no_learning_loss,
    placement_loss,
    q_loss,
)
from stacker.transformer_net import TransformerNet

# Cap on the length of the whole gradient in one update. DouZero's default (--max_grad_norm 40.,
# douzero/dmc/arguments.py); decision log 2026-11-12, loop control. A run can name another cap.
MAX_GRAD_NORM = 40.0

# The control loop settings are DouZero's code defaults (douzero/dmc/arguments.py); decision log
# 2026-11-12, loop control.
# Probability of a random action on a turn with a choice (--exp_epsilon).
EPSILON = 0.01

# The ExIt arm's close late choices (decision log 2026-12-24, ExIt arm).
# Late: at most this many cards the player cannot see. Few cards left makes a play-out short.
EXIT_MAX_UNSEEN = 25
# Close: the net's best move beats its second best by at most this many points. The remaining-mistakes
# check found about two thirds of the 300M net's late losses at or below this gap.
EXIT_CLOSE_GAP = 0.098
# How many of the net's best moves are compared: the one it plays and up to two others.
EXIT_TOP_MOVES = 3
# Chance that a close late choice is played out. Each choice gets the same chance, so a hand with many
# of them is not cut to the same number as a hand with few; 0.11 is about one choice per hand.
EXIT_PLAY_OUT_CHANCE = 0.11
# Size of the random number that seeds the play-outs of one choice.
EXIT_SEED_BITS = 64

# RMSprop: step size (--learning_rate), how much of the running average of squared gradients is
# kept each step (--alpha), and the small number added to its square root so a step never
# divides by zero (--epsilon). Momentum is 0 (--momentum).
LEARNING_RATE = 1e-4
RMSPROP_ALPHA = 0.99
RMSPROP_EPS = 1e-5
RMSPROP_MOMENTUM = 0.0
# The control's optimizer, by the name build_optimizer takes.
CONTROL_OPTIMIZER = "rmsprop"
# Adam, the optimizer arm (decision log 2026-11-22, Arms: Adam): PyTorch's defaults. How much of
# the running averages of the gradient and of its square is kept each step, and the small number
# added to the square root so a step never divides by zero. AdamW, the transformer's optimizer, uses
# the same two and adds weight decay, which each run sets (NO_WEIGHT_DECAY for the others).
ADAM_BETAS = (0.9, 0.999)
ADAM_EPS = 1e-8
NO_WEIGHT_DECAY = 0.0
# AdamW decays the weights with at least this many dimensions: the matrices and embedding tables.
# Biases, LayerNorm gains and the two single learned vectors have one, and are left alone.
MIN_DIMS_TO_DECAY = 2
# The learning-rate ramp's first step, as a share of the full rate (decision log 2026-12-24, ExIt
# arm; Strehl 2026 restarts from roughly 10%).
RAMP_START_SHARE = 0.1

# The match net's targets are looked up here: each seat's win chance and expected rating change at every
# score a match can reach. Built once per process, in about 10 ms.
MATCH_WIN_TABLE = match_win_table()
MATCH_ELO_TABLE = match_elo_table(MATCH_WIN_TABLE)

# M3 trains a specialist for one config: 4 players, 1 deck.
NUM_PLAYERS = 4
# Average moves in one hand of each config, by number of players: heuristic in every seat, 1,000 dev
# deals (results/characterization/<config>_game-shape_heuristic_dev_n1000_seed13.json, moves_mean).
# The generalist picks its hands' configs by these (draw_num_players).
MOVES_PER_HAND = {3: 31.9, 4: 41.0, 5: 47.7, 6: 78.8, 7: 86.3, 8: 101.5}

# Samples in one update: DouZero's --batch_size 32 times --unroll_length 100.
SAMPLES_PER_UPDATE = 3200
# Finished hands the queue holds before actors must wait. At about 68 samples a hand this is
# about 1.4 updates' worth, close to DouZero's 50 buffers of 100 steps (1.5), so queued samples
# are at most a couple of updates older than the weights. About 64 MB when full.
QUEUE_MAX_HANDS = 64
# A sample is four arrays (state, history, its mask, the action) and then the return.
ARRAYS_PER_SAMPLE = 4
# Sample reuse (set 12, decision log 2026-11-26): the pool keeps the most recent samples, and
# each fresh batch is followed by this many extra updates on batches drawn from it. The control
# makes none. With one extra update every sample is drawn about once more while it is in the
# pool, whatever the pool's size: each batch draws SAMPLES_PER_UPDATE of the pool's samples and a
# sample stays for pool_samples / SAMPLES_PER_UPDATE batches. The size only sets how old the
# reused samples get: 1M is about 310 batches. About 15 GB held in memory when full.
CONTROL_REUSE_UPDATES = 0
REUSE_POOL_SAMPLES = 1_000_000
# Longest the learner waits for one hand before the run fails. A hand takes well under a second,
# so a wait this long means the actors have died, and stopping beats hanging without a word.
QUEUE_TIMEOUT_SECONDS = 60
# Updates between saved checkpoints. A placeholder: stage 4 sets it from the probe's updates
# per hour.
CHECKPOINT_EVERY_UPDATES = 100

# The fast actor (decision log 2026-11-25, design C): hands each actor keeps in play at once,
# whose choice turns share one net call per pass, and how many learner updates it may fall
# behind before copying the new weights (1: it takes every update).
FAST_ACTOR_HANDS = 64
FAST_ACTOR_REFRESH_EVERY = 1
# The updates a fast actor's own net "holds" before its first copy: one below any real count,
# so the first refresh always makes a whole, version-checked copy (see fast_actor_loop).
HELD_BEFORE_FIRST_COPY = -1

# The frozen policies a best-response actor can play its three fixed seats with (stage plan
# specialist, stage 2). Any other fixed_policy value is the path of a checkpoint to load.
FIXED_POLICY_HEURISTIC = "heuristic"
FIXED_POLICY_RANDOM = "random"
# greedy is the known-answer opponent: deterministic habits a best response can punish (stage
# plan specialist, stage 2, amended 2026-12-02).
FIXED_POLICY_GREEDY = "greedy"

# Moved from scripts/evaluate_checkpoints.py (stage plan specialist, stage 2 piece 1): BR actors
# load frozen nets with load_checkpoint_net, and src code must not import from scripts.
# Evaluation plays the net's best action on every turn: no random moves (equation 15).
EVAL_EPSILON = 0.0

# The config.json keys that set the net's sizes and the history it reads (stage 5). A run's
# checkpoint is scored with the net and window its own config names.
NET_CONFIG_KEYS = ("width", "hidden_layers", "history_hidden", "history_window")
# Configs written before stage 5 have none of those keys: every such run was the control, since
# the settings did not exist yet (decision: Nate, 2026-11-22, piece 5, option C).
CONTROL_NET_CONFIG = {
    "width": DEFAULT_MLP_WIDTH,
    "hidden_layers": DEFAULT_HIDDEN_LAYERS,
    "history_hidden": DEFAULT_HISTORY_HIDDEN,
    "history_window": HISTORY_WINDOW,
}
# The two kinds of net a run can train, named by the config key "net". Only a transformer's config
# has the key: every config without it, older ones included, is an MLP.
NET_MLP = "mlp"
NET_TRANSFORMER = "transformer"
# The config keys that set a transformer's sizes, named like TransformerNet's arguments. Its window
# is under history_window, as for the MLP.
TRANSFORMER_SHAPE_KEYS = (
    "width",
    "num_layers",
    "num_heads",
    "feed_forward_width",
    "q_head_width",
)


def choose_action_with_scores(q_net, decision, epsilon, rng):
    """
    Picks which legal action to play for one decision (spec part 7, equations 6-7), and returns the
    net's scores with it, so a caller that needs both runs the net once.
    q_net: a QNet. decision: (state, history, mask, action_matrix) from encode_decision;
      action_matrix is [K, ACTION_DIM], one row per legal action, in legal_actions order.
    epsilon: probability of a random pick on a turn that has a choice.
    rng: a random.Random; the only source of randomness here.
    Returns (index, q_values). index: an int in [0, K), the row of the chosen action. q_values: list
      of K floats, the net's Q for each legal action, or None when the net did not make the pick
      (a forced turn or an exploring one).
    """
    action_matrix = decision[3]
    num_actions = len(action_matrix)

    # Equation 6: a forced turn has nothing to choose, so the net is not called and no random
    # number is drawn.
    if num_actions == 1:
        return 0, None

    # Equation 7, exploring: every legal action is equally likely.
    if rng.random() < epsilon:
        return rng.randrange(num_actions), None

    # Equation 7, greedy: score the K actions as a batch of one decision. With one decision in
    # the batch there are no padded action rows, so the argmax needs no action mask.
    batch = collate_decisions([decision])
    # no_grad: acting never trains, so torch keeps no record for gradients.
    with torch.no_grad():
        q_values = q_net(*batch)  # [1, K]

    # argmax returns the lowest index among equal scores, so ties resolve the same way every run.
    return int(q_values[0].argmax()), q_values[0].tolist()


def choose_action(q_net, decision, epsilon, rng):
    """
    Picks which legal action to play for one decision: choose_action_with_scores without the scores.
    Takes the same arguments. Returns an int in [0, K): the row of the chosen action.
    """
    index, _ = choose_action_with_scores(q_net, decision, epsilon, rng)
    return index


def moves_to_play_out(q_values, num_unseen_cards):
    """
    Names the moves worth trying besides the one the net plays, if this is a close late choice.
    q_values: list of K floats, the net's Q for each legal action, in legal_actions order.
    num_unseen_cards: int, how many cards the player to act cannot see.
    Returns a list of action indexes, best first: the net's 2nd and 3rd best moves, or only the 2nd
    when K = 2. The list is empty when the choice is forced, too early or not close.

    Both inputs are known to the player at the table, so a choice is never picked because of what the
    hidden cards would make of it. That would teach the net to expect luck it cannot see coming.
    """
    # A forced turn has no other move to try.
    if len(q_values) == 1:
        return []
    if num_unseen_cards > EXIT_MAX_UNSEEN:
        return []

    # Action indexes from the highest Q to the lowest. sorted keeps equal scores in index order, so the
    # first entry is the move argmax picks in choose_action, also on a tie.
    ranked_actions = sorted(range(len(q_values)), key=q_values.__getitem__, reverse=True)

    # Only the top two decide whether the choice is close; the 3rd move may be far behind.
    top_two_gap = q_values[ranked_actions[0]] - q_values[ranked_actions[1]]
    if top_two_gap > EXIT_CLOSE_GAP:
        return []
    return ranked_actions[1:EXIT_TOP_MOVES]


def net_config_of(config):
    """
    The net sizes and history window a run used: a dict with NET_CONFIG_KEYS.
    config: the run's config.json, loaded.
    A config with none of NET_CONFIG_KEYS is from before stage 5 and gets the control's values.
    Raises ValueError for a config with some of the keys but not all: a stage 5 config always
    has every one, so a gap is a broken record, never filled in.
    """
    missing = []
    for key in NET_CONFIG_KEYS:
        if key not in config:
            missing.append(key)
    if len(missing) == len(NET_CONFIG_KEYS):
        return CONTROL_NET_CONFIG
    elif missing:
        raise ValueError(f"run config lacks {missing}; it has the other stage 5 net keys")
    else:
        return config


def build_net(config):
    """
    Builds the net a run's config describes, with fresh starting weights. Training and loading both
    build here, so a saved net is always loaded into the net it was trained as.
    config: the run's config.json, loaded, or a dict with the same net keys. "net" names the kind.
      A config without it is an MLP, whose sizes and window net_config_of reads.
    Returns (net, history_window): a QNet or a TransformerNet on the CPU, and the number of history
      moves its decisions must be encoded with.
    Raises ValueError for an unknown kind.
    """
    net_kind = config.get("net", NET_MLP)
    if net_kind == NET_TRANSFORMER:
        # The window also sets the size of the net's table of move ages.
        history_window = config["history_window"]
        net = TransformerNet(
            width=config["width"],
            num_layers=config["num_layers"],
            num_heads=config["num_heads"],
            feed_forward_width=config["feed_forward_width"],
            q_head_width=config["q_head_width"],
            window=history_window,
            # Only a move-attention arm's config has the key.
            move_attention=config.get("move_attention", False),
        )
    elif net_kind == NET_MLP:
        # The head is read from the run's own config: only a classifier or match run has the key,
        # so any other run, older ones included, is an mse net. The oracle width is read the same
        # way: only an oracle arm's config has oracle_ranks. The blend is only in a match net's
        # config. It is not in the saved weights, so it must come from here; QNet refuses a match
        # head without one.
        net_config = net_config_of(config)
        history_window = net_config["history_window"]
        net = QNet(
            width=net_config["width"],
            hidden_layers=net_config["hidden_layers"],
            history_hidden=net_config["history_hidden"],
            head=config.get("head", HEAD_MSE),
            oracle_dim=oracle_dim_of(oracle_ranks_of(config)),
            match_blend=config.get("match_blend"),
        )
    else:
        raise ValueError(f'net must be "{NET_MLP}" or "{NET_TRANSFORMER}", got {net_kind!r}')
    return net, history_window


def load_checkpoint_net(path, config):
    """
    Builds the net a checkpoint file holds, at the sizes its run used, ready to play.
    path: a checkpoint_<updates done>.pt written by stacker.dmc.train (a net's state_dict).
    config: the run's config.json, loaded; build_net reads the net's kind, sizes and window.
    Returns (net, history_window): the net on the CPU, in eval mode, and the number of history
      moves its decisions must be encoded with.
    """
    # A kind, size, head or oracle width that does not match the saved weights makes load_state_dict
    # raise, so it fails loudly. A wrong window would not in the MLP (the LSTM reads any number of
    # rows), nor a wrong number of heads in the transformer (they split the same matrices). Both
    # come from the run's own config instead of a default.
    net, history_window = build_net(config)
    # map_location: a checkpoint is saved from the CPU copy, but loading must not depend on it.
    # weights_only: the file holds tensors only, so torch refuses to run any code stored in it.
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    # Eval mode turns off anything that behaves differently in training (dropout, batch
    # statistics). Neither net has any today; this keeps evaluation right if one is added.
    net.eval()
    return net, history_window


def checkpoint_agent(net, history_window, observation, actions, rng):
    """
    Plays the action the net scores highest (equation 15).
    net, history_window: as load_checkpoint_net returns them. The caller binds both with
    functools.partial, since play_out calls an agent as agent(observation, actions, rng).
    observation, actions, rng: as play_out passes them. Returns one of actions.
    A forced turn (one legal action) returns it without calling the net; equal scores go to the
    lowest index; no gradients are recorded. All three are choose_action's own behaviour.
    A net with the match head also gets the match scores the seat sees.
    """
    with_match_scores = net.head == HEAD_MATCH
    decision = encode_decision(
        observation, actions, history_window, with_match_scores=with_match_scores
    )
    # With epsilon 0 choose_action still draws one number from rng on a turn with a choice, and
    # then never takes the random branch. The draw is the same on every replay of a deal.
    index = choose_action(net, decision, EVAL_EPSILON, rng)
    return actions[index]


class OracleCheckpointAgent:
    """
    checkpoint_agent for an oracle-input arm (decision log 2026-12-10): each decision's state also
    carries the true owners of the unseen cards of the arm's ranks, read from the real hand.
    play_out hands an agent only the Observation, so the evaluator binds the hand itself:
    stacker.evaluate.bind_true_state sets true_state on every agent whose needs_true_state is
    True, right after it deals. Only this agent reads it; every other seat sees what it always did.
    net, history_window: as load_checkpoint_net returns them. oracle_ranks: the run's rank group.
    Called as agent(observation, actions, rng) -> one of actions, like checkpoint_agent.
    """

    needs_true_state = True

    def __init__(self, net, history_window, oracle_ranks):
        self.net = net
        self.history_window = history_window
        self.oracle_ranks = oracle_ranks
        # The HandState of the hand being played; None until the evaluator binds one.
        self.true_state = None

    def __call__(self, observation, actions, rng):
        # Without a bound hand the block would be missing, and the net would play blind.
        if self.true_state is None:
            raise ValueError("an oracle agent was called before a hand was bound to it")
        # play_out changes the bound state in place, so this is the position the seat faces.
        oracle_block = oracle_owner_block(self.true_state, observation.seat, self.oracle_ranks)
        decision = encode_decision(observation, actions, self.history_window, oracle_block)
        index = choose_action(self.net, decision, EVAL_EPSILON, rng)
        return actions[index]


def batched_choices(net, decisions, device):
    """
    Picks the best legal action for B decisions with one net call: the step a batched actor
    takes in place of B calls to choose_action (epsilon 0). The greedy half of
    choose_actions_batched; the throughput probes call it directly.
    net: a QNet or a TransformerNet already on `device`.
    decisions: list of B encode_decision tuples, any mix of K.
    device: a torch.device.
    Returns a list of B ints; entry b is the chosen row of decision b's action_matrix.
    """
    # collate_decisions pads every action list to the longest K in the batch.
    net_inputs = collate_decisions(decisions)
    on_device = []
    for tensor in net_inputs:
        on_device.append(tensor.to(device))
    action_mask = on_device[4]  # [B, K], True for real actions
    with torch.no_grad():
        q_values = net(*on_device)  # [B, K], padded slots hold 0
    # A padded slot holds 0, which would beat real actions that all score below 0, so it is set
    # to minus infinity before the argmax. argmax runs along the action axis, one per decision.
    masked_q = q_values.masked_fill(~action_mask, float("-inf"))
    # tolist() copies the answers to the CPU, which waits for the GPU to finish: the timing
    # around this call then covers the whole batch, not just queueing it.
    return masked_q.argmax(dim=1).tolist()


def choose_actions_batched(q_net, decisions, epsilon, rngs, device):
    """
    Picks the action for many decisions at once, each exactly as choose_action would (spec
    part 7, equations 6-7), with one net call for all the greedy picks: the fast actor's pick.
    q_net: a QNet or a TransformerNet already on `device`.
    decisions: list of N (state, history, mask, action_matrix) tuples from encode_decision, any
      mix of action counts K, forced turns (K = 1) included.
    epsilon: probability of a random pick on a turn that has a choice.
    rngs: list of N random.Random; rngs[n] is decision n's hand's rng. Several decisions may
      share one rng; each draws from it in list order.
    device: a torch.device, where q_net is.
    Returns a list of N ints; entry n is the chosen row of decision n's action_matrix.

    Each decision draws from its rng exactly what choose_action draws, in the same order:
    nothing on a forced turn, one number to decide whether to explore, and one more to pick the
    random action if it does. So a hand's rng is left where choose_action would leave it, and
    the hand's later picks and the next deal from it are unchanged.
    """
    choices = []
    # Decisions that take the net's best action, by position in `decisions`; scored together.
    greedy_positions = []
    greedy_decisions = []
    for position in range(len(decisions)):
        decision = decisions[position]
        rng = rngs[position]
        num_actions = len(decision[3])

        # Equation 6: a forced turn has nothing to choose; no net call, no random draw.
        if num_actions == 1:
            choices.append(0)
        # Equation 7, exploring: every legal action is equally likely.
        elif rng.random() < epsilon:
            choices.append(rng.randrange(num_actions))
        # Equation 7, greedy: a placeholder until the one net call below fills it in.
        else:
            choices.append(None)
            greedy_positions.append(position)
            greedy_decisions.append(decision)

    # One batched call for every greedy pick; answer i belongs to greedy_positions[i].
    if len(greedy_decisions) > 0:
        greedy_choices = batched_choices(q_net, greedy_decisions, device)
        for index in range(len(greedy_positions)):
            choices[greedy_positions[index]] = greedy_choices[index]
    return choices


def extra_rows_at_choice(
    state, observation, actions, decision, q_values, q_net, epsilon, history_window, exit_rng
):
    """
    Makes the ExIt arm's extra samples at one choice: at a close late choice, with chance
    EXIT_PLAY_OUT_CHANCE, plays the net's other top moves to the end of the hand on the same deal.
    state: the HandState at the choice, every hand known; not changed.
    observation, actions: what the seat to act sees, and its K legal actions.
    decision: encode_decision's (state_vector, history, history_mask, action_matrix) for them.
    q_values: list of K floats, the net's scores for the actions.
    q_net, epsilon, history_window: the net that finishes the hand in every seat, its exploration
      probability and its history length, the same as in the real hand.
    exit_rng: a random.Random used for nothing else, so the real hand's random numbers stay put.
    Returns a list of samples in self_play_hand's form, one per move played out, best first: the same
      view as the real move's sample, the other move, and the score the seat got after it. The list
      is empty when the choice is not close and late, or not drawn.

    Only the tried move becomes a sample. The moves after it are thrown away: in them the other seats
    read a player who just made a move the net would not make, which is not how it really plays.
    """
    other_moves = moves_to_play_out(q_values, len(unseen_cards(observation)))
    if len(other_moves) == 0:
        return []
    if exit_rng.random() >= EXIT_PLAY_OUT_CHANCE:
        return []

    def net_agent(playout_observation, playout_actions, agent_rng):
        playout_decision = encode_decision(playout_observation, playout_actions, history_window)
        return playout_actions[choose_action(q_net, playout_decision, epsilon, agent_rng)]

    actions_to_try = []
    for index in other_moves:
        actions_to_try.append(actions[index])
    # replay_moves works on copies of the deal, and hands each move the same random numbers. Those
    # come from their own seed, so they never repeat the numbers of the next draw above.
    playout_rng = random.Random(exit_rng.getrandbits(EXIT_SEED_BITS))
    seat_agents = [net_agent] * len(state.hands)
    scores = replay_moves(state, observation.history, actions_to_try, seat_agents, playout_rng)

    state_vector, history, history_mask, action_matrix = decision
    extra_samples = []
    for index, score in zip(other_moves, scores):
        # The slice keeps a leading axis, [1, ACTION_DIM], as the real move's sample does.
        tried_action = action_matrix[index : index + 1].copy()
        extra_samples.append((state_vector, history, history_mask, tried_action, float(score)))
    return extra_samples


def self_play_hand(
    state,
    q_net,
    epsilon,
    rng,
    history_window=HISTORY_WINDOW,
    fixed_seats=(),
    fixed_agent=None,
    oracle_ranks=NO_ORACLE,
    exit_rng=None,
):
    """
    Plays one dealt hand with q_net in every seat and returns a training sample per decision
    (spec part 8, equations 8-9). Seats listed in fixed_seats are played by fixed_agent instead,
    and their decisions are not samples. One fixed seat with heuristic_agent is the
    heuristic-chair arm; three fixed seats with a frozen policy is best-response training
    (Stage 2, model page module `fixed`).
    state: a HandState, already dealt (changed in place, as play_out does).
    q_net: a QNet. With the match head, each net decision's state also carries state.match_scores as
      its seat sees them, and state_vector below is STATE_DIM + MATCH_SCORES_DIM wide.
    epsilon: exploration probability, passed to choose_action.
    rng: a random.Random; drives every random pick in the hand.
    history_window: int, moves of history each decision is encoded with (H below).
    fixed_seats: tuple of int seats in range(len(state.hands)); empty means every seat is the
      net (the control).
    fixed_agent: an agent (observation, actions, rng) -> action that plays every fixed seat;
      None exactly when fixed_seats is empty.
    oracle_ranks: tuple of rank indices (stacker.oracle.ORACLE_GROUPS). Set, every net decision's
      state also carries the true owners of the unseen cards of those ranks (oracle-input arms,
      decision log 2026-12-10), and state_vector below is STATE_DIM + ORACLE_DIM wide.
      NO_ORACLE, the default, is every other run.
    exit_rng: a random.Random for the ExIt arm's draws and play-outs, apart from rng; None, the
      default, makes no extra samples. Only for pure self-play without oracle_ranks.
    Returns (samples, trace).
      samples: list in play order, one per net decision, forced turns included. Each is
        (state_vector [STATE_DIM], history [H, MOVE_DIM], history_mask [H],
        taken_action [1, ACTION_DIM], hand_return): the first three as encode_decision gives
        them, taken_action the one row of the action that was played, hand_return a float, the
        deciding seat's final score (2, 1 or 0). For a net with the match head, hand_return is the
        deciding seat's three targets instead, (points, Elo, win), as match_targets gives them.
        With exit_rng, the extra samples of extra_rows_at_choice follow after all of these.
      trace: the list of (seat, action) from play_out. With no fixed seats, samples[n] is the
        decision behind trace[n]; otherwise the samples follow the trace with the fixed seats'
        turns skipped.
    """
    # A seat outside the table would match no seat and silently give pure self-play.
    num_seats = len(state.hands)
    for seat in fixed_seats:
        if seat not in range(num_seats):
            raise ValueError(f"fixed_seats must be seats 0-{num_seats - 1}, got {seat}")
    # Fixed seats with no agent to play them, or an agent with no seat, is a wiring mistake.
    if len(fixed_seats) > 0 and fixed_agent is None:
        raise ValueError("fixed_seats needs a fixed_agent to play them")
    if len(fixed_seats) == 0 and fixed_agent is not None:
        raise ValueError("fixed_agent given but fixed_seats is empty")
    # The play-outs seat the plain net everywhere, so they would not match these two kinds of hand.
    if exit_rng is not None and (len(fixed_seats) > 0 or len(oracle_ranks) > 0):
        raise ValueError("exit_rng is only for self-play with no fixed seats and no oracle ranks")

    # The net's own head decides, so a match net cannot be run without its scores by mistake.
    with_match_scores = q_net.head == HEAD_MATCH

    # Filled by the agent below while the hand is played. The return is not known yet, so each
    # record keeps the seat, to look its score up afterwards.
    records = []
    # The ExIt arm's samples; their scores are known at once, from the play-outs.
    extra_samples = []

    def recording_agent(observation, actions, agent_rng):
        # The oracle block is read from `state`, the real hand: play_out changes it in place,
        # so at this call it is the position the deciding seat faces.
        oracle_block = None
        if len(oracle_ranks) > 0:
            oracle_block = oracle_owner_block(state, observation.seat, oracle_ranks)
        decision = encode_decision(
            observation, actions, history_window, oracle_block, with_match_scores
        )
        index, q_values = choose_action_with_scores(q_net, decision, epsilon, agent_rng)
        state_vector, history, history_mask, action_matrix = decision

        # No scores means a forced or exploring turn: the net made no choice to compare against.
        if exit_rng is not None and q_values is not None:
            extra_samples.extend(
                extra_rows_at_choice(
                    state, observation, actions, decision, q_values,
                    q_net, epsilon, history_window, exit_rng,
                )
            )

        # Only the played action is kept: the loss gives the other K - 1 actions no gradient
        # (equation 5). The slice keeps a leading axis, [1, ACTION_DIM], so the sample still
        # looks like a decision with one candidate. copy() lets the K-row matrix be freed.
        taken_action = action_matrix[index : index + 1].copy()
        records.append((observation.seat, state_vector, history, history_mask, taken_action))
        return actions[index]

    # The same net, and so the same agent, sits in every seat that is not fixed.
    # Fixed seats' decisions are not recorded. A decision's target is its seat's final score,
    # which there measures fixed_agent playing on, not the net; learning from it would pull
    # the net's Q toward fixed_agent's values (off-policy Monte Carlo, Sutton & Barto 5.5).
    # fixed_agent draws from the same hand rng play_out hands every agent, so the hand
    # still replays exactly from its stream name.
    agents = []
    for seat in range(num_seats):
        if seat in fixed_seats:
            agents.append(fixed_agent)
        else:
            agents.append(recording_agent)
    trace, hand_points = play_out(state, agents, rng)

    # A match net learns what the hand did to the match, which depends on the scores before it.
    if with_match_scores:
        samples = samples_from_records(records, hand_points, state.match_scores)
    else:
        samples = samples_from_records(records, hand_points)
    return samples + extra_samples, trace


def samples_from_records(records, hand_points, match_scores=None):
    """
    Turns one finished hand's decision records into training samples (spec part 8, equation 8).
    records: list in play order of (seat, state_vector, history, history_mask, taken_action).
    hand_points: list, the hand's final score per seat, as play_out or points gives it.
    match_scores: None, or for a match net the four match scores the hand was played at.
    Returns a list of (state_vector, history, history_mask, taken_action, hand_return), one per
      record, in the same order. hand_return is the seat's final score, a float; with match_scores
      it is the seat's (points, Elo, win) targets.
    """
    if match_scores is None:
        seat_returns = []
        for seat_points in hand_points:
            seat_returns.append(float(seat_points))
    else:
        seat_returns = match_targets(match_scores, hand_points, MATCH_WIN_TABLE, MATCH_ELO_TABLE)

    # Equation 8: every decision a seat made gets that seat's final result as its target. There
    # is no discount and no reward before the end, so early and late decisions get the same one.
    samples = []
    for seat, state_vector, history, history_mask, taken_action in records:
        samples.append((state_vector, history, history_mask, taken_action, seat_returns[seat]))
    return samples


class HandSlot:
    """
    One hand in play in a fast actor: the actor keeps many slots and moves them all one decision
    per pass (advance_slots), so their net calls can share one batch.
    hand_index: int, which hand of the actor's stream this is (see hand_stream_name).
    rng: the hand's random.Random; it dealt the hand and draws every pick in it.
    state: the HandState, already dealt; changed in place as the hand is played.
    trace: list of (seat, action) played so far, as play_out keeps it.
    records: one (seat, state_vector, history, history_mask, taken_action) per decision so far,
      as self_play_hand keeps them; the returns are added when the hand ends.
    """

    def __init__(self, hand_index, rng, state):
        self.hand_index = hand_index
        self.rng = rng
        self.state = state
        self.trace = []
        self.records = []


def advance_slots(slots, q_net, epsilon, history_window, device):
    """
    One pass of a fast actor (spec parts 7-8): every slot whose hand is still in play makes one
    decision, and all those decisions share one net call (choose_actions_batched).
    Each hand is played exactly as self_play_hand plays it, a turn at a time: play_out's loop
    run across many hands in step instead of one hand to the end.
    slots: list of HandSlot; changed in place.
    q_net: a QNet or a TransformerNet on `device`. epsilon, history_window: as in self_play_hand.
    device: a torch.device, where q_net is.
    Returns a list of (slot, samples), one per hand that ended in this pass, in slot order;
      samples as self_play_hand gives them. A finished slot stays in `slots`, finished; the
      caller replaces it.
    """
    # The turn each in-play slot takes this pass, gathered first so one call can pick them all.
    playing_slots = []
    pass_actions = []
    pass_decisions = []
    pass_rngs = []
    for slot in slots:
        # A finished hand has no seat to act; it waits for the caller to replace it.
        if slot.state.turn is None:
            continue
        # The same three steps play_out takes each turn: the legal actions, what the acting
        # seat can see, and that view encoded for the net.
        actions = legal_actions(slot.state)
        observation = observe(slot.state, slot.trace)
        decision = encode_decision(observation, actions, history_window)
        playing_slots.append(slot)
        pass_actions.append(actions)
        pass_decisions.append(decision)
        pass_rngs.append(slot.rng)

    choices = choose_actions_batched(q_net, pass_decisions, epsilon, pass_rngs, device)

    finished = []
    for index in range(len(playing_slots)):
        slot = playing_slots[index]
        choice = choices[index]
        state_vector, history, history_mask, action_matrix = pass_decisions[index]
        action = pass_actions[index][choice]

        # Recorded as self_play_hand records it: only the played action's row, with a leading
        # axis, and the seat, to look its final score up when the hand ends.
        taken_action = action_matrix[choice : choice + 1].copy()
        slot.records.append(
            (slot.state.turn, state_vector, history, history_mask, taken_action)
        )
        # Then the turn is played, as in play_out: the trace first, then the state.
        slot.trace.append((slot.state.turn, action))
        apply_action(slot.state, action)

        if slot.state.turn is None:
            finished.append((slot, samples_from_records(slot.records, points(slot.state))))
    return finished


def collate_samples(samples):
    """
    Stacks B samples into the tensors QNet.forward and q_loss take (spec part 8, equation 9).
    samples: list of B samples from self_play_hand, each (state_vector, history, history_mask,
      taken_action [1, ACTION_DIM], hand_return).
    Returns (net_inputs, taken_index, returns).
      net_inputs: (state [B, STATE_DIM], history [B, H, MOVE_DIM], history_mask [B, H],
        actions [B, 1, ACTION_DIM], action_mask [B, 1]), in QNet.forward's argument order. Each
        sample has one action row, so K = 1, nothing is padded and action_mask is all True.
      taken_index: int64 [B], all 0. returns: float32 [B], or [B, 3] for a match net's samples,
        whose hand_return is three targets.
    """
    # A sample without its return has the same four parts as an encode_decision result with one
    # legal action, so collate_decisions can stack it unchanged.
    decisions = []
    hand_returns = []
    for state_vector, history, history_mask, taken_action, hand_return in samples:
        decisions.append((state_vector, history, history_mask, taken_action))
        hand_returns.append(hand_return)
    net_inputs = collate_decisions(decisions)

    # The played action is the only row a sample keeps, so its column is always 0.
    taken_index = torch.zeros(len(samples), dtype=torch.int64)

    # One axis, [B], to match the taken Q in q_loss. A [B, 1] here would broadcast against [B]
    # into a [B, B] difference and average every sample against every return.
    returns = torch.tensor(hand_returns, dtype=torch.float32)
    return net_inputs, taken_index, returns


def pack_hand(samples):
    """
    Packs one hand's samples for the queue to the learner. Every number the net is fed is 0 or 1 but
    is stored in 32 bits, so a hand is about 1.5 MB. Here each takes one bit, and nothing is lost.
    samples: list of samples from self_play_hand, all of one hand.
    Returns (packed_arrays, hand_returns): for each of a sample's four arrays, a tuple (bits, shape,
      dtype) of that array stacked over the samples; and the list of the samples' returns.
    Raises ValueError for any other number, which a bit cannot hold.
    """
    packed_arrays = []
    for part in range(ARRAYS_PER_SAMPLE):
        rows = []
        for sample in samples:
            rows.append(sample[part])
        stacked = np.stack(rows)
        bits = stacked.astype(bool)
        if not np.array_equal(bits, stacked):
            raise ValueError("a sample holds a number that is not 0 or 1")
        packed_arrays.append((np.packbits(bits), stacked.shape, stacked.dtype))
    hand_returns = []
    for sample in samples:
        hand_returns.append(sample[ARRAYS_PER_SAMPLE])
    return packed_arrays, hand_returns


def unpack_hand(packed_hand):
    """
    Undoes pack_hand.
    packed_hand: what pack_hand returned.
    Returns the hand's samples, equal to the ones packed, in the same order.
    """
    packed_arrays, hand_returns = packed_hand
    stacked_arrays = []
    for bits, shape, dtype in packed_arrays:
        # The last byte is filled up with zeros, so the true number of values is given.
        values = np.unpackbits(bits, count=math.prod(shape))
        stacked_arrays.append(values.reshape(shape).astype(dtype))
    samples = []
    for sample_index, hand_return in enumerate(hand_returns):
        arrays = []
        for stacked in stacked_arrays:
            arrays.append(stacked[sample_index])
        samples.append((*arrays, hand_return))
    return samples


def count_samples_by_config(samples):
    """
    Counts how many of the samples come from each config. train logs it, so a generalist run that
    hardly trains on one config shows it.
    samples: list of samples from self_play_hand.
    Returns a dict from config name ("3p1d" to "8p2d", always all six) to its number of samples.
    """
    counts = {}
    for num_players in MOVES_PER_HAND:
        counts[config_name(num_players)] = 0
    for state_vector, _, _, _, _ in samples:
        # Read from what the net is fed, not from what the actor meant to deal. One bit is on in
        # this block, and its place is the number of players, counted from the smallest table.
        player_bit = int(state_vector[STATE_PLAYERS].argmax())
        counts[config_name(MIN_PLAYERS + player_bit)] += 1
    return counts


def shuffle_returns(samples, rng):
    """
    The label-shuffle control (spec part 13, equation 14): hands the batch's returns out again
    in a random order, so no sample's return has anything to do with its decision.
    samples: list of B samples from self_play_hand. Not changed.
    rng: a random.Random; decides the order.
    Returns a new list of B samples in the same order. Each keeps its state, history, mask and
      taken action and gets the return of a random sample of the batch. The B returns are the
      same numbers as before, each used once.

    A net trained on these batches has nothing to learn from: its loss must stay at the
    variance of the batch's returns. If it goes lower, something other than the decision is
    telling the net its return.
    """
    shuffled = []
    for _, _, _, _, hand_return in samples:
        shuffled.append(hand_return)
    # In place; every order of the B returns is equally likely.
    rng.shuffle(shuffled)

    # A sample is a tuple and cannot be changed, so each one is built again with its new return.
    shuffled_samples = []
    for index in range(len(samples)):
        state_vector, history, history_mask, taken_action, _ = samples[index]
        shuffled_samples.append(
            (state_vector, history, history_mask, taken_action, shuffled[index])
        )
    return shuffled_samples


class ReusePool:
    """
    The most recent samples the learner has trained on, for sample reuse (set 12).
    capacity: how many samples it holds. Once full, each new sample takes the slot of the oldest
      one, so the pool always holds the last `capacity` samples added.
    """

    def __init__(self, capacity):
        self.capacity = capacity
        self.samples = []
        # The slot the next sample goes in. Before the pool is full it is the end of the list;
        # after, it goes round the list, and the slot it points at always holds the oldest one.
        self.next_slot = 0

    def add(self, samples):
        """Adds a list of samples, overwriting the oldest once the pool is full."""
        for sample in samples:
            if len(self.samples) < self.capacity:
                self.samples.append(sample)
            else:
                self.samples[self.next_slot] = sample
            self.next_slot = (self.next_slot + 1) % self.capacity

    def draw(self, batch_size, rng):
        """
        Returns batch_size samples drawn at random from the pool, with replacement, so a draw
        works from the first batch on, even before the pool holds batch_size samples.
        rng: a random.Random, so a seed replays the draws.
        """
        return rng.choices(self.samples, k=batch_size)


def padding_order(sample):
    """
    Sort key that puts samples of about the same number of transformer tokens side by side.
    sample: one sample from self_play_hand.
    Returns (place of the number of players, moves of history): the table's size decides how many
      card and seat tokens a decision has, and the history how many move tokens.
    """
    state_vector, _, history_mask, _, _ = sample
    player_bit = int(state_vector[STATE_PLAYERS].argmax())
    return player_bit, int(history_mask.sum())


def learner_step(
    q_net,
    optimizer,
    samples,
    win_loss_weight=DEFAULT_WIN_LOSS_WEIGHT,
    samples_per_backward=None,
    max_grad_norm=MAX_GRAD_NORM,
):
    """
    Updates q_net once from one batch of samples (spec part 9, equations 10-11).
    q_net: a QNet or a TransformerNet; its weights are changed in place.
    optimizer: a torch optimizer built over q_net.parameters(). Passed in, so the caller picks
      the optimizer and its settings.
    samples: list of B samples from self_play_hand.
    win_loss_weight: float, how much a match net's win error counts; other heads ignore it.
    samples_per_backward: int >= 1, how many samples go through the net at once (gradient
      accumulation). It lowers the memory an update needs and leaves the update the same up to
      float rounding. The samples are sorted first (padding_order), which saves time. None sends
      the whole batch through at once, in the order given.
    max_grad_norm: float, the cap on the length of the whole gradient (equation 11).
    Returns (loss, gradient_norm), both floats: the loss on this batch before the update (the
      mean squared error for an mse head, the cross-entropy for a classifier head, the three
      squared errors added for a match head), and the length of the gradient before clipping.
    The update runs on the device q_net's weights are on (spec part 12, equation 13).
    """
    if samples_per_backward is None:
        samples_per_backward = len(samples)
    else:
        # The transformer pads every decision of a part to the longest one in it: 73 tokens become
        # 129 when a 4-player decision shares a part with an 8-player one. Sorted, a part holds
        # decisions of about one length. The order does not change the batch's mean gradient.
        samples = sorted(samples, key=padding_order)
    device = next(q_net.parameters()).device

    # backward() adds to the gradients already stored on the weights, so the ones from the last
    # update are cleared first. Clearing here, not after the step, leaves this update's
    # gradients readable once the function returns.
    optimizer.zero_grad()

    # The batch goes through in parts, and that same adding builds the whole batch's gradient.
    # Each part's backward() frees what its forward pass kept, so memory holds one part at a time.
    batch_loss = 0.0
    for start in range(0, len(samples), samples_per_backward):
        part = samples[start:start + samples_per_backward]
        net_inputs, taken_index, returns = collate_samples(part)

        # The part is built on the CPU. PyTorch cannot combine tensors on different devices, so
        # every tensor is moved to where the weights are. When that is the CPU, .to() hands back
        # the same tensor and nothing is copied.
        inputs_on_device = []
        for tensor in net_inputs:
            inputs_on_device.append(tensor.to(device))
        net_inputs = inputs_on_device
        taken_index = taken_index.to(device)
        returns = returns.to(device)

        # Equation 10: Q of each played action against its hand's return. A classifier head (spec
        # part 18, eq. 5') is trained on its three placement logits instead: Q folds them into one
        # number, which would give the three classes no separate signal.
        if q_net.head == HEAD_CLASSIFIER:
            # head_outputs takes every input but the action mask, which comes last. The mask is
            # not needed: the loss only reads the taken action, which is always a real one.
            state, history, history_mask, actions, _ = net_inputs
            logits = q_net.head_outputs(state, history, history_mask, actions)  # [part, 1, 3]
            loss = placement_loss(logits, taken_index, returns)  # scalar
        elif q_net.head == HEAD_MATCH:
            # The same holds for a match net: Q is its three outputs blended, and an error on the
            # blend would not say which output was wrong. returns holds the three targets,
            # [part, 3].
            state, history, history_mask, actions, _ = net_inputs
            outputs = q_net.head_outputs(state, history, history_mask, actions)  # [part, 1, 3]
            loss = match_loss(outputs, taken_index, returns, win_loss_weight)  # scalar
        else:
            q_values = q_net(*net_inputs)  # [part, 1]
            loss = q_loss(q_values, taken_index, returns)  # scalar

        # loss is the mean over this part. Weighted by the part's share of the batch, the parts
        # add up to the mean over the batch, also when the last part is smaller than the others.
        share_of_batch = len(part) / len(samples)
        (loss * share_of_batch).backward()
        # detach(): the loss is only reported from here on, so it is cut loose from the gradient
        # record.
        batch_loss += float(loss.detach()) * share_of_batch

    # Equation 11: treat all the weights' gradients as one long vector. If it is longer than
    # max_grad_norm, every gradient is scaled by the same factor so the length is exactly
    # max_grad_norm: the direction is kept and one odd batch cannot cause a huge step. The call
    # returns the length it measured before scaling. It runs once, on the whole batch's gradient.
    gradient_norm = torch.nn.utils.clip_grad_norm_(q_net.parameters(), max_grad_norm)
    optimizer.step()
    return batch_loss, float(gradient_norm)


def build_optimizer(
    q_net,
    optimizer=CONTROL_OPTIMIZER,
    learning_rate=LEARNING_RATE,
    weight_decay=NO_WEIGHT_DECAY,
):
    """
    Builds the optimizer a run names, over q_net's weights (spec part 17).
    q_net: a QNet or a TransformerNet, already on the device it trains on: the optimizer keeps
      running averages per weight and creates them where the weights are.
    optimizer: "rmsprop" (the control), "adam" (the optimizer arm) or "adamw" (the transformer).
    learning_rate: the step size, for any of them.
    weight_decay: "adamw" only. Each update first shrinks the matrices and embedding tables by
      learning_rate * weight_decay of their size (decision log 2026-12-30, weight decay).
    Returns a torch optimizer. Every other setting is a constant of this file.
    Raises ValueError for any other name, so a typo cannot quietly train the control, and for a
    weight decay with an optimizer that has none.
    """
    if optimizer != "adamw" and weight_decay != NO_WEIGHT_DECAY:
        raise ValueError(f"weight_decay needs the adamw optimizer, got {optimizer!r}")
    if optimizer == "rmsprop":
        return torch.optim.RMSprop(
            q_net.parameters(),
            lr=learning_rate,
            alpha=RMSPROP_ALPHA,
            eps=RMSPROP_EPS,
            momentum=RMSPROP_MOMENTUM,
        )
    if optimizer == "adam":
        return torch.optim.Adam(
            q_net.parameters(), lr=learning_rate, betas=ADAM_BETAS, eps=ADAM_EPS
        )
    if optimizer == "adamw":
        # Decay pulls a weight toward 0. In a matrix or an embedding table that keeps the net from
        # leaning on a few large weights. Biases, LayerNorm gains and single learned vectors only
        # shift or scale what passes through, so they are left alone. They all have one axis.
        decayed_weights = []
        other_weights = []
        for weights in q_net.parameters():
            if weights.dim() >= MIN_DIMS_TO_DECAY:
                decayed_weights.append(weights)
            else:
                other_weights.append(weights)
        # The decayed group is first: train reads the decay back from it.
        weight_groups = [
            {"params": decayed_weights, "weight_decay": weight_decay},
            {"params": other_weights, "weight_decay": NO_WEIGHT_DECAY},
        ]
        return torch.optim.AdamW(
            weight_groups, lr=learning_rate, betas=ADAM_BETAS, eps=ADAM_EPS
        )
    raise ValueError(f'optimizer must be "rmsprop", "adam" or "adamw", got {optimizer!r}')


def optimizer_file_of(checkpoint_path):
    """
    The file that holds the optimizer's memory at a checkpoint: train saves optimizer_<updates>.pt
    beside every checkpoint_<updates>.pt.
    checkpoint_path: str or Path of a checkpoint_<updates>.pt. Returns a Path, which may not exist:
      runs made before 2026-12-26 saved the net alone.
    """
    checkpoint_path = Path(checkpoint_path)
    return checkpoint_path.with_name(checkpoint_path.name.replace("checkpoint_", "optimizer_"))


def ramped_learning_rate(full_rate, updates_done, ramp_updates):
    """
    The learning rate of one update: it climbs in a straight line from RAMP_START_SHARE of the full
    rate to the full rate, then stays there.
    full_rate: float, the rate after the ramp.
    updates_done: int, updates made before this one (0 for the first).
    ramp_updates: int, updates the climb takes; 0 means no ramp.
    Returns a float.

    Why ramp: Adam sizes its steps from running averages of past gradients. A run that starts from
    a saved net has none, so its first averages rest on a few batches and full steps could damage
    a good net. Small steps give the averages time to fill.
    """
    # Also the no-ramp case: with ramp_updates 0 even the first update is past the ramp.
    if updates_done >= ramp_updates:
        return full_rate
    share_climbed = updates_done / ramp_updates
    share_of_full = RAMP_START_SHARE + (1 - RAMP_START_SHARE) * share_climbed
    return full_rate * share_of_full


def hand_stream_name(seed, actor_id, hand_index):
    """
    The name of the random stream one training hand is dealt and played from.
    seed: the run's seed. actor_id: which actor plays the hand (0 in the one-process loop).
    hand_index: that actor's hand count, from 0.
    Returns a string; random.Random(that string) is the hand's rng.

    All three numbers are in the name, so no two runs, no two actors of a run, and no two hands
    of an actor share a deal. The "train:" prefix keeps the name different from every evaluation
    stream, which are f"{seed}:{hand}" and f"{seed}:{worker}:{hand}" (characterize.py).
    """
    return f"train:{seed}:{actor_id}:{hand_index}"


def draw_num_players(seed, actor_id, hand_index):
    """
    Picks which config one training hand of a generalist run is played on.
    seed, actor_id, hand_index: as in hand_stream_name.
    Returns the number of players, 3 to 8, which also fixes the decks and the hand size.

    Every move is one training sample, so a config with long hands would fill most of each batch if
    all configs were picked equally often. Each is picked in proportion to 1 / its moves per hand
    instead, which gives all six about the same number of samples (decision log 2026-12-07, "M6
    config mix").
    """
    # A stream of its own, so the pick takes no random numbers from the stream that deals the cards
    # and plays the hand.
    config_rng = random.Random(hand_stream_name(seed, actor_id, hand_index) + ":config")
    player_counts = []
    weights = []
    for num_players, moves_per_hand in MOVES_PER_HAND.items():
        player_counts.append(num_players)
        weights.append(1 / moves_per_hand)
    # choices returns a list, here of one pick.
    return config_rng.choices(player_counts, weights=weights)[0]


def train_one_process(seed, num_updates, samples_per_update, head=HEAD_MSE):
    """
    Runs the whole training loop in this process: play hands, fill a batch, update, repeat
    (spec parts 7-9). The same seed gives the same result on every run.
    seed: int; fixes the net's starting weights and every hand.
    num_updates: how many learner_step calls to make.
    samples_per_update: batch size B of each update.
    head: the net's output head, HEAD_MSE (the control) or HEAD_CLASSIFIER (spec part 18).
    Returns a list of num_updates (loss, gradient_norm) pairs, in update order, as learner_step
      gives them.
    """
    # QNet() draws its starting weights from torch's global random stream, so seeding that
    # stream first fixes them.
    torch.manual_seed(seed)
    q_net = QNet(head=head)
    optimizer = torch.optim.RMSprop(
        q_net.parameters(),
        lr=LEARNING_RATE,
        alpha=RMSPROP_ALPHA,
        eps=RMSPROP_EPS,
        momentum=RMSPROP_MOMENTUM,
    )

    # Samples played but not yet trained on. A hand rarely ends exactly on a batch boundary, so
    # what is left over after a batch is cut starts the next one: every sample is used once.
    waiting_samples = []
    hands_played = 0
    results = []
    for _ in range(num_updates):
        while len(waiting_samples) < samples_per_update:
            # One rng per hand. The 0 is the actor id: this process plays the part of actor 0
            # of the many-actor loop.
            hand_rng = random.Random(hand_stream_name(seed, 0, hands_played))
            state = new_hand(NUM_PLAYERS, hand_rng)
            # The net that acts is the net being trained, so the actor always plays with the
            # newest weights (equation 12 with nothing to copy).
            samples, _ = self_play_hand(state, q_net, EPSILON, hand_rng)
            waiting_samples.extend(samples)
            hands_played += 1

        batch = waiting_samples[:samples_per_update]
        waiting_samples = waiting_samples[samples_per_update:]
        results.append(learner_step(q_net, optimizer, batch))
    return results


def make_shared_nets(context, device_names, start_net):
    """
    Builds the nets the learner writes its weights into: one per device, readable by every
    process the parent starts (weight-copy probe, step 13f, design C; the fast actor).

    A CUDA tensor passed to a spawned process travels as a handle to the same GPU memory, not
    as a copy, so a child reading the net sees the learner's later writes. That handle holds
    only while the process that made the tensor is alive: the parent makes these nets and
    outlives every child. A CPU net needs share_memory() for the same effect.

    context: the spawn multiprocessing context the run's processes come from.
    device_names: list of str, one per net, e.g. ["cuda:0", "cuda:1"], or ["cpu", "cpu"] in
        the laptop tests.
    start_net: the learner's net, of either kind; each shared net is a copy of it, so it has the same
        sizes and weights.
        A copy, not the net itself: start_net (the learner's net, say) can move or change
        without touching the shared nets.
    Returns (shared_nets, version):
      shared_nets: list of nets in eval mode, one per device name, holding start_net's weights.
      version: a shared integer, 0 now; the learner raises it by one before and one after each
        write (see write_weights), so a reader can tell new weights from old.
    """
    shared_nets = []
    for device_name in device_names:
        net = copy.deepcopy(start_net).to(torch.device(device_name))
        net.eval()
        if device_name == "cpu":
            net.share_memory()
        shared_nets.append(net)

    # "q": a signed 64-bit integer; the Value's own lock lets the learner raise it safely.
    version = context.Value("q", 0)
    return shared_nets, version


def write_weights(learner_net, shared_nets, version):
    """
    Copies the learner's weights into every shared net and times each copy (step 13f; the
    learner's side of the fast actor).

    The version works as a write flag as well as a counter: it is raised once before the copies
    (odd: a write is under way) and once after they have finished (even: every shared net holds
    one whole set of weights). A reader that sees the same even value before and after its own
    read knows no write overlapped it. So updates written = version // 2.

    learner_net: the learner's net, on its own device.
    shared_nets: list of nets from make_shared_nets.
    version: the shared integer from make_shared_nets; even on entry.
    Returns a list of float, the seconds each shared net's copy took, in shared_nets order.
    """
    with version.get_lock():
        version.value += 1

    copy_seconds = []
    learner_weights = learner_net.state_dict()
    for shared_net in shared_nets:
        copy_start = time.perf_counter()
        # load_state_dict copies into the shared net's existing tensors, so the memory every
        # reader holds a handle to is overwritten in place; it never swaps in new tensors.
        shared_net.load_state_dict(learner_weights)
        # A GPU copy only queues work; waiting for it makes the time real and makes sure the
        # weights are in place before the version below says so.
        if shared_net_device(shared_net).type == "cuda":
            torch.cuda.synchronize(shared_net_device(shared_net))
        copy_seconds.append(time.perf_counter() - copy_start)

    with version.get_lock():
        version.value += 1
    return copy_seconds


def refresh_private_net(private_net, shared_net, version, held_updates, refresh_every):
    """
    Design C's actor side (step 13f; the fast actor's refresh): copies the shared net into the actor's own net once the
    learner is refresh_every or more updates ahead of it; otherwise does nothing.

    The copy is kept only if the version was the same even value before and after it (see
    write_weights): odd means a write was under way, and a changed value means one started
    during the copy, so either way the copy may mix old and new weights and is made again.

    private_net: the actor's own net, on the same device as shared_net.
    shared_net: the net from make_shared_nets for that device.
    version: the shared integer from make_shared_nets.
    held_updates: int, how many learner updates private_net's weights include.
    refresh_every: int >= 1, how many updates the learner may get ahead before a copy.
    Returns (held_updates, copy_seconds): the updates private_net now includes, and the
    seconds spent copying, 0.0 when no copy was due.
    """
    copy_seconds = 0.0
    while True:
        before = version.value
        # Updates fully written so far; an odd value means the next one is being written.
        if before // 2 - held_updates < refresh_every:
            return held_updates, copy_seconds
        if before % 2 == 1:
            continue

        copy_start = time.perf_counter()
        private_net.load_state_dict(shared_net.state_dict())
        # Wait for the copy to finish before reading the version again, or a write that started
        # after the copy was queued could go unseen.
        if shared_net_device(shared_net).type == "cuda":
            torch.cuda.synchronize(shared_net_device(shared_net))
        copy_seconds += time.perf_counter() - copy_start

        if version.value == before:
            return before // 2, copy_seconds


def shared_net_device(net):
    """The device a net's weights live on."""
    return next(net.parameters()).device


def draw_chair_seat(hand_rng, num_seats):
    """
    One seat for one hand: the heuristic chair's, or a best response's learning seat. Uniform
    over the num_seats seats, drawn from the hand's own rng so the hand replays from its stream
    name. Returns an int in range(num_seats).
    """
    return hand_rng.randrange(num_seats)


def fixed_policy_agent(fixed_policy):
    """
    The agent a best-response actor plays its fixed seats with (stage plan specialist, stage 2).
    fixed_policy: FIXED_POLICY_HEURISTIC, FIXED_POLICY_RANDOM, FIXED_POLICY_GREEDY, or the path
      of a checkpoint_*.pt;
      that run's config.json, in the same folder, names the net's sizes and history window.
    Returns an agent(observation, actions, rng). A checkpoint becomes checkpoint_agent on the
    loaded net: greedy (epsilon 0), in eval mode, no gradients, and reading history at the
    frozen run's own window, which may differ from the best response's.
    The net is a copy read from disk, not the shared net the learner writes into, so the policy
    stays frozen for the whole run. A missing file raises (FileNotFoundError from open).
    The net's weights are moved to shared memory, so train builds this agent once and every actor
    process reads the one copy (see the share_memory comment below).
    """
    if fixed_policy == FIXED_POLICY_HEURISTIC:
        return heuristic_agent
    if fixed_policy == FIXED_POLICY_RANDOM:
        return random_agent
    if fixed_policy == FIXED_POLICY_GREEDY:
        return greedy_agent

    checkpoint_path = Path(fixed_policy)
    with open(checkpoint_path.parent / "config.json") as config_file:
        frozen_config = json.load(config_file)
    frozen_net, frozen_window = load_checkpoint_net(checkpoint_path, frozen_config)
    # One copy for all actors, not one each: teapot's cores share an L3 cache in groups of six,
    # and six private copies of a W1024 net (26.5 MB each) do not fit beside each other, which
    # halved the actor rate in the 2026-11-12 finding. Nothing trains this net, so sharing it
    # never lets the learner's updates reach the frozen seats.
    frozen_net.share_memory()
    # play_out calls an agent with (observation, actions, rng) only, so the net and its window
    # are bound in here.
    return functools.partial(checkpoint_agent, frozen_net, frozen_window)


def actor_loop(
    actor_id,
    seed,
    actor_net,
    sample_queue,
    epsilon,
    history_window,
    heuristic_chair=False,
    frozen_agent=None,
    oracle_ranks=NO_ORACLE,
    exit_arm=False,
    mixed_configs=False,
):
    """
    Plays hands forever and queues their samples: the target function of one actor process
    (spec parts 7-8). Never returns; the process that started it ends it.
    actor_id: int, this actor's number, from 0. seed: int, the run's seed.
    actor_net: a net whose weights are in shared memory. The learner writes new weights into
      that memory, so this actor's next forward pass uses them without being told.
    sample_queue: a bounded multiprocessing queue. Each item put on it is
      (actor_id, hand_index, None, packed_hand, num_extra_rows): the samples of one finished
      hand, packed by pack_hand, its hand number, and how many of those samples are ExIt's
      extra rows. The None stands where a fast actor puts the weight version it held
      (fast_actor_loop): this actor plays on the shared net itself, so it holds no copy that
      could be behind.
    epsilon: exploration probability, passed to self_play_hand.
    history_window: int, the run's history window, passed to self_play_hand. The samples arrive
      at the learner already encoded at this window, so the learner needs no window of its own.
    heuristic_chair: True plays one random seat of every hand with heuristic_agent (set 8);
      that seat's decisions are not samples (see self_play_hand). False is the control.
    frozen_agent: None is self-play. Otherwise a best response (stage plan specialist, stage 2):
      each hand one learning seat, drawn after the deal, plays actor_net and gives the samples;
      the other three play frozen_agent, as fixed_policy_agent built it once in train.
    oracle_ranks: passed to self_play_hand; NO_ORACLE except in an oracle-input arm.
    exit_arm: True adds ExIt's extra rows to every hand's samples (extra_rows_at_choice). False,
      the control, plays the same deals and makes none.
    mixed_configs: True deals each hand as the config draw_num_players picks for it, 3p1d to 8p2d (a
      generalist run). False deals every hand as 4p1d.
    With a match net the actor plays whole matches: each hand is played at the scores the hand
    before it left, back to 0-0-0-0 once a seat has won. The deals are the ones a plain net gets.
    Raises ValueError for heuristic_chair together with frozen_agent: they are separate arms.
    """
    if heuristic_chair and frozen_agent is not None:
        raise ValueError("heuristic_chair and frozen_agent are separate arms: set one of them")

    # By default torch spreads one forward pass over every core. With one actor process per
    # core that would be many times more threads than cores, each waiting on the others.
    torch.set_num_threads(1)

    # A match net reads the match scores, so it has to meet hands at every score a match reaches.
    # A plain net never reads them, and its hands stay as they were, each at 0-0-0-0.
    plays_matches = actor_net.head == HEAD_MATCH
    match_scores = START_SCORES

    hands_played = 0
    while True:
        # One rng per hand: no two actors of a run, and no two runs, play the same deal.
        hand_rng = random.Random(hand_stream_name(seed, actor_id, hands_played))
        num_players = NUM_PLAYERS
        if mixed_configs:
            num_players = draw_num_players(seed, actor_id, hands_played)
        state = new_hand(num_players, hand_rng)
        if plays_matches:
            state.match_scores = list(match_scores)

        # The seat is drawn after the deal, so the cards dealt are the control's; only the play
        # that follows differs.
        fixed_seats = ()
        fixed_agent = None
        if heuristic_chair:
            fixed_seats = (draw_chair_seat(hand_rng, len(state.hands)),)
            fixed_agent = heuristic_agent
        elif frozen_agent is not None:
            # A best response: every seat but the learning one plays the frozen policy. The
            # learning seat moves from hand to hand, so the best response learns all four
            # seats' positions against it.
            learning_seat = draw_chair_seat(hand_rng, len(state.hands))
            frozen_seats = []
            for seat in range(len(state.hands)):
                if seat != learning_seat:
                    frozen_seats.append(seat)
            fixed_seats = tuple(frozen_seats)
            fixed_agent = frozen_agent

        # ExIt's coin flips and play-outs draw from a stream of their own, one per hand. Taking
        # them from hand_rng would change the real hand's later random moves, and the arm and its
        # control would no longer play alike from the same deals.
        exit_rng = None
        if exit_arm:
            exit_rng = random.Random(hand_stream_name(seed, actor_id, hands_played) + ":exit")

        # The learner may be writing new weights while this hand is played, with no lock, as
        # in DouZero: a decision can be scored by a mix of the old and new weights, which
        # differ by one small update.
        samples, trace = self_play_hand(
            state,
            actor_net,
            epsilon,
            hand_rng,
            history_window,
            fixed_seats,
            fixed_agent,
            oracle_ranks,
            exit_rng,
        )

        # An ExIt hand has the net in every seat, so it has one sample per move played (the trace)
        # and every sample past those is an extra row.
        num_extra_rows = 0
        if exit_arm:
            num_extra_rows = len(samples) - len(trace)

        if plays_matches:
            # self_play_hand played the hand in state itself, so state now holds who went out 1st
            # and 2nd. The samples already have their targets, so moving the scores on is safe.
            first_seat = state.finish_order[0]
            second_seat = state.finish_order[1]
            match_scores = scores_after_hand(match_scores, first_seat, second_seat)
            # No win shares means the match is still on, a tie at the top included.
            if final_win_shares(match_scores, POINTS_TO_WIN, SCORE_CAP) is not None:
                match_scores = START_SCORES

        # put waits while the queue is full. That wait is the brake: actors cannot make
        # samples faster than the learner uses them and fill memory.
        # The queue copies each hand to the learner process, so the hand is packed small first.
        sample_queue.put((actor_id, hands_played, None, pack_hand(samples), num_extra_rows))
        hands_played += 1


def fast_actor_loop(
    actor_id,
    seed,
    device_name,
    shared_net,
    version,
    sample_queue,
    epsilon,
    history_window,
    hands=FAST_ACTOR_HANDS,
    mixed_configs=False,
):
    """
    Plays hands forever and queues their samples: the target function of one fast actor
    process (spec parts 7-8; design C, decision log 2026-11-25). Never returns; the process
    that started it ends it.

    Unlike actor_loop, the actor scores with its own net on its own device, keeps `hands` hands
    in play at once and moves them all one decision per pass (advance_slots), so the pass's
    choice turns share one net call. Before each pass it copies the learner's newest weights
    from shared_net if it is behind (refresh_private_net).

    actor_id: int, from 0. seed: int, the run's seed; hand n of this actor is dealt from
      hand_stream_name(seed, actor_id, n), as actor_loop deals it.
    device_name: str, where this actor's net lives and scores, e.g. "cuda:1" or "cpu".
    shared_net, version: from make_shared_nets, the net on this actor's device that the
      learner writes into, and the shared version counter.
    sample_queue: a bounded multiprocessing queue. Each item put on it is
      (actor_id, hand_index, held_updates, packed_hand, 0): one finished hand's samples, packed
      by pack_hand, its hand number, and how many learner updates the weights
      that played its last decision include. The 0 stands where actor_loop puts its count of
      ExIt's extra rows: the fast actor makes none.
    epsilon, history_window: as in actor_loop.
    hands: int, hands kept in play at once.
    mixed_configs: as in actor_loop. True deals each hand as the config draw_num_players picks for
      it, so the hands in play at once can be of different configs. False deals 4p1d only.
    """
    # One thread per actor, as in actor_loop: many actors share the cores.
    torch.set_num_threads(1)
    device = torch.device(device_name)

    # The actor's own net: the same sizes as the shared one, on this actor's device. Its weights
    # are replaced by the first refresh below, so the copy made here only sets the shape.
    own_net = copy.deepcopy(shared_net).to(device)
    own_net.eval()
    # The copy above may have been taken while the learner was writing, so it is not trusted:
    # one below any real count makes the first refresh_private_net call a whole copy.
    held_updates = HELD_BEFORE_FIRST_COPY

    # The first `hands` hands of this actor's stream; next_hand_index is the next one to deal.
    slots = []
    next_hand_index = 0
    for _ in range(hands):
        slots.append(deal_slot(seed, actor_id, next_hand_index, mixed_configs))
        next_hand_index += 1

    while True:
        held_updates, _ = refresh_private_net(
            own_net, shared_net, version, held_updates, FAST_ACTOR_REFRESH_EVERY
        )
        finished = advance_slots(slots, own_net, epsilon, history_window, device)

        for slot, samples in finished:
            # put waits while the queue is full: the brake that keeps actors from running
            # ahead of the learner, as in actor_loop.
            sample_queue.put((actor_id, slot.hand_index, held_updates, pack_hand(samples), 0))

        # Every finished slot gets the next hand of the stream, so the actor stays at `hands`.
        for position in range(len(slots)):
            if slots[position].state.turn is None:
                slots[position] = deal_slot(seed, actor_id, next_hand_index, mixed_configs)
                next_hand_index += 1


def deal_slot(seed, actor_id, hand_index, mixed_configs):
    """
    Deals one hand of a fast actor's stream: the same config and cards actor_loop deals for it.
    seed, actor_id, hand_index: as in hand_stream_name.
    mixed_configs: True deals the config draw_num_players picks for this hand. False deals 4p1d.
    Returns a HandSlot, dealt and ready to play.
    """
    rng = random.Random(hand_stream_name(seed, actor_id, hand_index))
    num_players = NUM_PLAYERS
    if mixed_configs:
        num_players = draw_num_players(seed, actor_id, hand_index)
    return HandSlot(hand_index, rng, new_hand(num_players, rng))


def train(
    seed,
    num_actors,
    run_dir,
    num_updates,
    samples_per_update=SAMPLES_PER_UPDATE,
    checkpoint_every=CHECKPOINT_EVERY_UPDATES,
    device="cpu",
    shuffle_control=False,
    learning_rate=LEARNING_RATE,
    epsilon=EPSILON,
    optimizer=CONTROL_OPTIMIZER,
    width=DEFAULT_MLP_WIDTH,
    hidden_layers=DEFAULT_HIDDEN_LAYERS,
    history_hidden=DEFAULT_HISTORY_HIDDEN,
    history_window=HISTORY_WINDOW,
    fast_actor=False,
    actor_hands=FAST_ACTOR_HANDS,
    actor_devices=("cpu",),
    heuristic_chair=False,
    head=HEAD_MSE,
    reuse_updates=CONTROL_REUSE_UPDATES,
    reuse_pool_samples=REUSE_POOL_SAMPLES,
    fixed_policy=None,
    start_checkpoint=None,
    continue_optimizer=False,
    oracle_ranks=NO_ORACLE,
    ramp_updates=0,
    exit_arm=False,
    match_blend=None,
    win_loss_weight=DEFAULT_WIN_LOSS_WEIGHT,
    mixed_configs=False,
    transformer_shape=None,
    weight_decay=NO_WEIGHT_DECAY,
    max_grad_norm=MAX_GRAD_NORM,
    samples_per_backward=None,
    half_precision_blocks=False,
):
    """
    Runs the training loop with actors in their own processes (spec parts 7-9 and 12).
    seed: int; fixes the starting weights and every actor's hands. The run is still not
      repeatable bit for bit: which actor's hand reaches the queue first depends on timing.
    num_actors: how many actor processes to start.
    run_dir: path of the run's directory, created if missing. It gets log.jsonl, one line per
      update, and checkpoint_<updates done>.pt files, each a net's state_dict held on the CPU,
      so it loads on a machine with no GPU. checkpoint_000000.pt is the net before any
      update: random weights, or θ₀ for a best response.
      Beside each later checkpoint it gets optimizer_<updates done>.pt: the running averages the
      optimizer keeps per weight, and its learning rate. The two files together are enough to
      continue training. It is saved from the learner's device, so load it with map_location.
      A directory that already has a log.jsonl is an earlier run and is refused (FileExistsError).
    num_updates: how many learner_step calls to make.
    samples_per_update: batch size B of each update.
    checkpoint_every: a checkpoint is saved after every this many updates, and after the last.
    device: where the learner's net lives and the updates run, e.g. "cpu" or "cuda". Where the
      actors play is separate: on the CPU, or on actor_devices with fast_actor.
    shuffle_control: True runs the label-shuffle control: every batch goes through
      shuffle_returns before its update. False (a normal run) leaves the batches alone.
    The rest are what the exploration arms vary (spec parts 16-17); the defaults are the control.
    learning_rate, optimizer, weight_decay: the step size, "rmsprop", "adam" or "adamw", and the
      decay for "adamw", passed to build_optimizer.
    epsilon: probability that an actor plays a random action on a turn with a choice.
    width, hidden_layers, history_hidden: the MLP's sizes, for both nets. Not read for a
      transformer.
    history_window: moves of history the actors encode each decision with (0 = none).
    head: the net's output head, HEAD_MSE, HEAD_CLASSIFIER (spec part 18) or HEAD_MATCH, for both
      nets. The actors' nets are copies of these, so they carry it too; learner_step picks the loss
      from it.
    fast_actor: False runs actor_loop, which plays on one shared CPU net. True runs
      fast_actor_loop (design C, decision log 2026-11-25): each actor scores with its own net
      on one of actor_devices and keeps actor_hands hands in play; the learner writes its new
      weights into one shared net per device after every update (write_weights).
    actor_hands: int, hands each fast actor keeps in play. Unused when fast_actor is False.
    actor_devices: device names the fast actors are spread over, actor a on
      actor_devices[a % len(actor_devices)], e.g. ("cuda:0", "cuda:1"). Unused when fast_actor
      is False.
    heuristic_chair: True seats heuristic_agent in one random seat of every hand (set 8); only
      the actor_loop path has the chair, so it is refused with fast_actor.
    reuse_updates: extra updates after each fresh batch, each on samples_per_update samples
      drawn from a ReusePool of the last reuse_pool_samples samples trained on (set 12). 0, the
      control, makes no pool. An update in the log is one fresh batch with its extra updates:
      update, samples_total and the checkpoint names count fresh samples only, so a reuse run
      lines up with the control on every plot by samples.
    Each log line also has reuse_loss and reuse_gradient_norm: the mean over this update's
      extra updates, or None when reuse_updates is 0.
    Each log line also has actor_lag_mean and actor_lag_max: over the hands this update took,
      how many updates older than the learner's the weights that finished each hand were. Both
      are None when fast_actor is False.
    fixed_policy: None is self-play. Otherwise a best response (stage plan specialist, stage 2):
      the actors play three seats of every hand with this frozen policy (see actor_loop). Only
      the actor_loop path has frozen seats, so it is refused with fast_actor, and it is refused
      with heuristic_chair, a separate arm. It needs start_checkpoint.
    start_checkpoint: None starts from the seed's random weights. Otherwise the path of a
      checkpoint_*.pt whose weights (θ₀) both nets start from; its run's config.json, in the
      same folder, must name the same sizes, window and head as this run (ValueError if not). A
      match run starts from a plain net instead, copied in by load_plain_weights.
      The optimizer is built after the load, so it starts fresh on the loaded weights, unless
      continue_optimizer is set.
      Without fixed_policy the run is self-play that carries on from θ₀: the ExIt arm and its
      control (stage plan specialist_arms, step 2), and a generalist run. Either kind of actor can
      play it. Refused with heuristic_chair.
    continue_optimizer: True also loads the optimizer's memory saved beside start_checkpoint, so
      the first update is the one the earlier run would have made on the same batch. The actors
      still deal from this run's seed: the earlier run's seed would replay its deals. False starts
      the optimizer with no memory. Not read without start_checkpoint.
    oracle_ranks: NO_ORACLE, or the ranks an oracle-input arm reveals (decision log 2026-12-10):
      every seat's decisions carry the true owners of the unseen cards of those ranks, and both
      nets read the wider state. Only the actor_loop self-play path has it, so it is refused
      with fast_actor, heuristic_chair and fixed_policy.
    ramp_updates: updates over which the learning rate climbs from RAMP_START_SHARE of
      learning_rate to all of it (ramped_learning_rate). 0, the control, uses learning_rate
      throughout. Extra reuse updates use the rate of their fresh batch. Each log line has the
      rate used, learning_rate.
    exit_arm: True is the ExIt arm (stage plan specialist_arms, step 2): the actors play out the
      other top moves at a share of the close late choices and send them as extra samples, which
      are trained on, and counted in samples_total, like any other. Only the actor_loop self-play
      path makes them, so it is refused with fast_actor, heuristic_chair, fixed_policy and
      oracle_ranks. Each log line has extra_rows_total: how many extra rows the learner has
      received so far, those still waiting for a batch included. False is the control, always 0.
    match_blend: HEAD_MATCH only, and required there (stage plan specialist_arms, step 3): the
      weights of points, Elo and win in the value that moves are picked by, for both nets. The
      actors then play whole matches. Only the actor_loop self-play path does, so a match run is
      refused with fast_actor, heuristic_chair, fixed_policy, oracle_ranks and exit_arm.
    win_loss_weight: how much the win output's error counts in the loss; points and Elo count 1.
      Used in every update and in the log's return_variance. Not read for the other heads.
    mixed_configs: True trains a generalist: every actor deals its hands from all six configs
      (draw_num_players), with either kind of actor. The arms were built for 4p1d only, so it is
      refused with heuristic_chair, fixed_policy, oracle_ranks, exit_arm and a match net. False is
      4p1d only.
      Each log line has samples_by_config: how many samples of each config were trained on so far.
    transformer_shape: None trains the MLP. Otherwise a dict with TRANSFORMER_SHAPE_KEYS, and
      "move_attention" True for a net with that part: both nets
      are transformers of those sizes that read history_window moves. Only self-play has been built
      for it, with either kind of actor and from either start, so it is refused with the classifier
      and match heads, heuristic_chair, fixed_policy, oracle_ranks and exit_arm.
    max_grad_norm, samples_per_backward: the gradient's cap and how many samples go through the net
      at once, passed to learner_step for every update, the extra reuse updates included.
    half_precision_blocks: True runs the transformer blocks of the learner's net in 16-bit numbers,
      which is faster. The actors' net, the saved weights and any later scoring stay in 32 bits.
    Returns (q_net, actor_net): the trained learner net, on device, and the shared net the
      actors played with, on the CPU, which holds the same weights.
    Must be called under `if __name__ == "__main__":` in a script: each actor process starts by
      importing the script again.
    """
    # The fast actor has no chair path: running it would silently turn the arm into the control.
    if fast_actor and heuristic_chair:
        raise ValueError("heuristic_chair runs on actor_loop only; drop fast_actor")
    # A best response on the fast actor would play all four seats with the learning net: a
    # self-play run recorded as a best response.
    if fixed_policy is not None and fast_actor:
        raise ValueError("fixed_policy runs on actor_loop only; drop fast_actor")
    if fixed_policy is not None and heuristic_chair:
        raise ValueError("heuristic_chair and fixed_policy are separate arms: set one of them")
    if fixed_policy is not None and start_checkpoint is None:
        raise ValueError("a best response starts from the policy it attacks: give start_checkpoint")
    # No run needs the chair with a saved start, so the pair is not tested.
    if start_checkpoint is not None and heuristic_chair:
        raise ValueError("start_checkpoint runs without heuristic_chair")
    # The oracle block is built in self_play_hand only. On any other path the arm would train
    # without it while its config says it had it.
    if len(oracle_ranks) > 0:
        if fast_actor or heuristic_chair or fixed_policy is not None:
            raise ValueError("oracle_ranks runs on plain self-play only (actor_loop)")
    # ExIt's extra rows are made in actor_loop's self-play hands only. The fast actor would skip
    # them and train the control under the arm's name. The others would stop every actor at its
    # first hand.
    if exit_arm:
        if fast_actor or heuristic_chair or fixed_policy is not None or len(oracle_ranks) > 0:
            raise ValueError("exit_arm runs on plain self-play only (actor_loop)")
    # Whole matches are played by actor_loop's self-play only. No other arm has been tested with
    # a match net.
    if head == HEAD_MATCH:
        if fast_actor or heuristic_chair or fixed_policy is not None or len(oracle_ranks) > 0:
            raise ValueError("a match net trains on plain self-play only (actor_loop)")
        if exit_arm:
            raise ValueError("exit_arm and the match head are separate arms: set one of them")
    # These arms were built for 4p1d and have not been tested on another config.
    if mixed_configs:
        if heuristic_chair or fixed_policy is not None or len(oracle_ranks) > 0:
            raise ValueError("mixed_configs runs on plain self-play only")
        if exit_arm or head == HEAD_MATCH:
            raise ValueError("mixed_configs runs without exit_arm and the match head")
    # The transformer has one output and no oracle input, and these arms were built on the MLP. Run
    # with it, they would train a plain MLP or a plain transformer under the arm's name.
    if transformer_shape is not None:
        if head != HEAD_MSE or len(oracle_ranks) > 0:
            raise ValueError("a transformer has the mse head and no oracle input")
        if heuristic_chair or fixed_policy is not None or exit_arm:
            raise ValueError("a transformer trains on plain self-play only")
    elif half_precision_blocks:
        raise ValueError("half_precision_blocks is a setting of the transformer")

    # Built once here, before any actor starts: a frozen checkpoint that cannot be read fails
    # now, and every actor plays the same shared-memory net (fixed_policy_agent).
    frozen_agent = None
    if fixed_policy is not None:
        frozen_agent = fixed_policy_agent(fixed_policy)

    # What build_net reads, under the names a run's config.json uses.
    if transformer_shape is None:
        net_config = {
            "net": NET_MLP,
            "width": width,
            "hidden_layers": hidden_layers,
            "history_hidden": history_hidden,
            "history_window": history_window,
            "head": head,
            "oracle_ranks": oracle_ranks,
            "match_blend": match_blend,
        }
    else:
        net_config = {"net": NET_TRANSFORMER, "history_window": history_window}
        for key in TRANSFORMER_SHAPE_KEYS:
            net_config[key] = transformer_shape[key]
        net_config["move_attention"] = transformer_shape.get("move_attention", False)

    # Both nets draw their starting weights from torch's global random stream, so seeding that
    # stream first fixes them. The net is built on the CPU whatever the device: a GPU has its
    # own random stream, and weights drawn there would differ from the CPU's for the same seed.
    torch.manual_seed(seed)
    q_net, _ = build_net(net_config)

    # A best response (stage plan specialist, stage 2) and the ExIt arm with its control start
    # from θ₀ instead. Loaded into the learner's net before the actors' net copies it, so both
    # start there. A size or head that does not match makes load_state_dict raise. A window that
    # does not match would not: the LSTM reads any number of rows, and the net would read history
    # it never trained on. So the window is checked by hand.
    if start_checkpoint is not None:
        with open(Path(start_checkpoint).parent / "config.json") as config_file:
            start_config = json.load(config_file)
        start_net, start_window = load_checkpoint_net(start_checkpoint, start_config)
        if start_window != history_window:
            raise ValueError(
                f"start checkpoint reads {start_window} history moves; this run {history_window}"
            )
        # The number of heads is not in the weights' sizes either: 4 heads of 32 and 8 heads of 16
        # split the same matrices, and the loaded net would attend in a way it never trained with.
        if transformer_shape is not None:
            for key in TRANSFORMER_SHAPE_KEYS:
                if start_config.get(key) != transformer_shape[key]:
                    raise ValueError(
                        f"start checkpoint has {key} {start_config.get(key)}; "
                        f"this run {transformer_shape[key]}"
                    )
        if head == HEAD_MATCH:
            # The match net has more inputs and outputs than the plain net it starts from, so the
            # weights are placed column by column. It then starts with the plain net's points values.
            load_plain_weights(q_net, start_net)
        else:
            q_net.load_state_dict(start_net.state_dict())

    # The actors' net: the same sizes and weights as the learner's, moved to memory that every
    # process can read. Actors get a handle to that memory, not a copy of the weights. The blend is
    # a setting and not a saved weight, so load_state_dict does not copy it: it is given again here.
    actor_net, _ = build_net(net_config)
    actor_net.load_state_dict(q_net.state_dict())
    actor_net.share_memory()

    # "spawn" starts each actor as a fresh Python process. The other way, "fork", copies this
    # process while torch's threads may hold locks, and the copy can then wait on them forever.
    # torch's multiprocessing is the standard library's, plus passing shared tensors by handle.
    context = torch.multiprocessing.get_context("spawn")

    # Fast actors: one net per actor device that the learner writes into and the actors copy
    # from, made while q_net still holds the run's starting weights (the seed's, or θ₀),
    # so every actor starts from them.
    shared_nets = None
    version = None
    if fast_actor:
        shared_nets, version = make_shared_nets(context, list(actor_devices), q_net)

    # Equation 13: the learner's weights move to the device, the actors' copy stays on the CPU.
    # The optimizer is built after the move, so the running averages it keeps per weight are
    # created on the device too.
    q_net.to(device)
    # Only now, when both kinds of actor net are made: make_shared_nets copies q_net with its
    # switches, and the actors must play in 32 bits, as the net will be scored.
    if half_precision_blocks:
        q_net.half_precision_blocks = True
    # On a GPU the learner's blocks are compiled: PyTorch joins their small steps into fewer, larger
    # GPU programs, so Python has less to launch. Same computation up to rounding. dynamic=True
    # makes one program do for every number of tokens.
    if transformer_shape is not None and torch.device(device).type == "cuda":
        for block in q_net.blocks:
            block.compile(dynamic=True)
    # A local name of its own: the argument `optimizer` is the name, this is the object.
    run_optimizer = build_optimizer(q_net, optimizer, learning_rate, weight_decay)
    # Adam sizes each weight's step from running averages of that weight's past gradients. Starting
    # with none, its first steps can be too large and undo part of what the net learned.
    # load_state_dict moves the averages to the device the weights are on.
    if start_checkpoint is not None and continue_optimizer:
        run_optimizer.load_state_dict(
            torch.load(optimizer_file_of(start_checkpoint), map_location="cpu", weights_only=True)
        )
        # The saved file also holds the earlier run's weight decay, which has just replaced this
        # run's. (It holds the learning rate too, but every update sets that again.)
        loaded_decay = run_optimizer.param_groups[0]["weight_decay"]
        if loaded_decay != weight_decay:
            raise ValueError(
                f"the optimizer to continue decays by {loaded_decay}; this run {weight_decay}"
            )

    # The directory may exist already: the training script makes it first, to write the run's
    # config. A log in it means an earlier run, which is kept, so stop before any actor starts.
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    log_path = run_dir / "log.jsonl"
    if log_path.exists():
        raise FileExistsError(f"{log_path} exists: an earlier run is in this directory")

    # The net before any update (random weights, or θ₀ from start_checkpoint): the starting point
    # every later checkpoint is compared with. Checkpoints are saved from the actors' copy because
    # it is on the CPU: a file saved from GPU weights asks for a GPU when it is loaded.
    torch.save(actor_net.state_dict(), run_dir / f"checkpoint_{0:06d}.pt")

    sample_queue = context.Queue(maxsize=QUEUE_MAX_HANDS)
    actors = []
    for actor_id in range(num_actors):
        # daemon: the actor is ended with this process, even if the cleanup below never runs.
        if fast_actor:
            device_index = actor_id % len(actor_devices)
            actor = context.Process(
                target=fast_actor_loop,
                args=(
                    actor_id,
                    seed,
                    actor_devices[device_index],
                    shared_nets[device_index],
                    version,
                    sample_queue,
                    epsilon,
                    history_window,
                    actor_hands,
                    mixed_configs,
                ),
                daemon=True,
            )
        else:
            actor = context.Process(
                target=actor_loop,
                args=(
                    actor_id,
                    seed,
                    actor_net,
                    sample_queue,
                    epsilon,
                    history_window,
                    heuristic_chair,
                    frozen_agent,
                    oracle_ranks,
                    exit_arm,
                    mixed_configs,
                ),
                daemon=True,
            )
        actor.start()
        actors.append(actor)

    # Its own stream, so the order it draws shares nothing with a hand stream ("train:...") or
    # an evaluation stream. One rng for the whole run: each batch gets the next order from it.
    shuffle_rng = None
    if shuffle_control:
        shuffle_rng = random.Random(f"shuffle:{seed}")

    # The reuse pool and its own stream, named so its draws share nothing with any other stream.
    reuse_pool = None
    reuse_rng = None
    if reuse_updates > 0:
        reuse_pool = ReusePool(reuse_pool_samples)
        reuse_rng = random.Random(f"reuse:{seed}")

    # Samples received but not yet trained on; what is left after a batch starts the next one.
    waiting_samples = []
    samples_by_actor = []
    for _ in range(num_actors):
        samples_by_actor.append(0)
    # ExIt's extra rows received so far. About 4% of the samples is expected of the 300M net; a
    # count of 0 in an ExIt run means the arm is not on.
    extra_rows_total = 0
    # Fresh samples trained on so far, by config: the counts add up to samples_total.
    samples_by_config = count_samples_by_config([])

    try:
        # "x": create the file, and fail if it is there after all.
        with open(log_path, "x") as log_file:
            for update_index in range(num_updates):
                update_start = time.perf_counter()
                # Actor lag of each hand taken this update: the learner has made update_index
                # updates so far, and the hand's last decision was played with weights that
                # include held_updates of them.
                hand_lags = []
                while len(waiting_samples) < samples_per_update:
                    # Raises queue.Empty after the timeout: see QUEUE_TIMEOUT_SECONDS.
                    actor_id, _, held_updates, packed_hand, num_extra_rows = sample_queue.get(
                        timeout=QUEUE_TIMEOUT_SECONDS
                    )
                    samples = unpack_hand(packed_hand)
                    waiting_samples.extend(samples)
                    samples_by_actor[actor_id] += len(samples)
                    extra_rows_total += num_extra_rows
                    if held_updates is not None:
                        hand_lags.append(update_index - held_updates)
                batch = waiting_samples[:samples_per_update]
                waiting_samples = waiting_samples[samples_per_update:]
                if shuffle_control:
                    batch = shuffle_returns(batch, shuffle_rng)

                learner_start = time.perf_counter()
                # The optimizer reads its rate from its parameter groups at every step, so
                # writing the ramp's rate there before the step is all the ramp needs.
                update_learning_rate = ramped_learning_rate(
                    learning_rate, update_index, ramp_updates
                )
                for parameter_group in run_optimizer.param_groups:
                    parameter_group["lr"] = update_learning_rate
                loss, gradient_norm = learner_step(
                    q_net,
                    run_optimizer,
                    batch,
                    win_loss_weight=win_loss_weight,
                    samples_per_backward=samples_per_backward,
                    max_grad_norm=max_grad_norm,
                )

                # Sample reuse: the fresh batch joins the pool first, so from the first update on
                # there is something to draw. The extra updates run before the weights are
                # copied, so the actors next play with weights that include all of them.
                reuse_losses = []
                reuse_gradient_norms = []
                if reuse_pool is not None:
                    reuse_pool.add(batch)
                    for _ in range(reuse_updates):
                        reuse_batch = reuse_pool.draw(samples_per_update, reuse_rng)
                        reuse_loss, reuse_gradient_norm = learner_step(
                            q_net,
                            run_optimizer,
                            reuse_batch,
                            win_loss_weight=win_loss_weight,
                            samples_per_backward=samples_per_backward,
                            max_grad_norm=max_grad_norm,
                        )
                        reuse_losses.append(reuse_loss)
                        reuse_gradient_norms.append(reuse_gradient_norm)

                # Equation 12: the new weights go where the actors read them. Fast actors copy
                # from one shared net per device; the old actors play on actor_net itself, so
                # its memory is written in place and their next forward pass uses it.
                if fast_actor:
                    write_weights(q_net, shared_nets, version)
                else:
                    actor_net.load_state_dict(q_net.state_dict())
                update_end = time.perf_counter()

                # The loss of a net that has learned nothing, to read the real loss against. It takes
                # the same win weight as the real loss, or the two could not be compared.
                # Worked out after the timers stop, so it is in neither wait_seconds nor
                # learner_seconds.
                batch_returns = []
                for _, _, _, _, hand_return in batch:
                    batch_returns.append(hand_return)
                return_variance = no_learning_loss(torch.tensor(batch_returns), win_loss_weight)

                batch_counts = count_samples_by_config(batch)
                for config in batch_counts:
                    samples_by_config[config] += batch_counts[config]

                # None when the run makes no extra updates.
                reuse_loss_mean = None
                reuse_gradient_norm_mean = None
                if len(reuse_losses) > 0:
                    reuse_loss_mean = sum(reuse_losses) / len(reuse_losses)
                    reuse_gradient_norm_mean = sum(reuse_gradient_norms) / len(
                        reuse_gradient_norms
                    )

                # None on the old path, where no hand carries a version.
                actor_lag_mean = None
                actor_lag_max = None
                if len(hand_lags) > 0:
                    actor_lag_mean = sum(hand_lags) / len(hand_lags)
                    actor_lag_max = max(hand_lags)

                # wait_seconds is time spent short of samples (the actors are the limit);
                # learner_seconds is the update, any extra reuse updates, and the copy (the
                # learner is the limit).
                # Whichever is larger names the bottleneck.
                updates_done = update_index + 1
                log_line = {
                    "update": updates_done,
                    # Fresh samples trained on so far, reused ones not counted: the x-axis of the
                    # learning curve.
                    "samples_total": updates_done * samples_per_update,
                    "loss": loss,
                    "return_variance": return_variance,
                    "gradient_norm": gradient_norm,
                    "learning_rate": update_learning_rate,
                    "reuse_loss": reuse_loss_mean,
                    "reuse_gradient_norm": reuse_gradient_norm_mean,
                    "wait_seconds": learner_start - update_start,
                    "learner_seconds": update_end - learner_start,
                    "samples_per_second": samples_per_update / (update_end - update_start),
                    "samples_by_actor": list(samples_by_actor),
                    "samples_by_config": samples_by_config,
                    "extra_rows_total": extra_rows_total,
                    "actor_lag_mean": actor_lag_mean,
                    "actor_lag_max": actor_lag_max,
                }
                log_file.write(json.dumps(log_line) + "\n")
                # flush: the line is on disk now, so a run that dies keeps its log so far.
                log_file.flush()

                if updates_done % checkpoint_every == 0 or updates_done == num_updates:
                    # Saved from actor_net because it is on the CPU. The old path gave it this
                    # update's weights a few lines up; the fast path leaves it alone between
                    # checkpoints (the actors read shared_nets), so it is given them here.
                    if fast_actor:
                        actor_net.load_state_dict(q_net.state_dict())
                    torch.save(
                        actor_net.state_dict(), run_dir / f"checkpoint_{updates_done:06d}.pt"
                    )
                    # The optimizer sizes each step from what it remembers of earlier gradients. A
                    # run that continues from the weights alone starts with no memory, and its first
                    # steps can be too large. A file of its own, so a checkpoint stays only a net.
                    torch.save(
                        run_optimizer.state_dict(), run_dir / f"optimizer_{updates_done:06d}.pt"
                    )
    finally:
        # Reached on success, on an error and on Ctrl-C: no actor outlives the run. An actor
        # never returns by itself, so it is ended from here.
        for actor in actors:
            actor.terminate()
        for actor in actors:
            actor.join()
    return q_net, actor_net
