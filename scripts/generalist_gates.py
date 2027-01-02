"""
The generalist's slow gates (stage plan generalist_explore, step 1, piece 7b): is training on all
six configs wired correctly? The fast ones are tests, in tests/test_net.py and tests/test_dmc.py.
All must pass before a generalist run trains on teapot.

1. Start loss. The loss is the average squared gap between the net's answer and the score. A new net
   answers about 0, so in each config its loss must be about the average squared score. The 300M net,
   which the pilot starts from, must show its usual loss on 4p1d. It never trained on the other five
   configs, so its loss there is reported and not judged.
2. One row per config as cards. A training row is turned back from numbers into cards and printed
   beside the same moment read from the game itself. The two must agree, and a person reads them.
3. Shuffled scores. A new net trains on all six configs while each batch's scores are dealt out again
   at random, so there is nothing to learn. The best it can do is answer the mean score every time,
   and the loss of that answer is the variance of the scores. A lower loss is a loss measured
   wrongly, or rows that can see each other. A loss still well above it is a net that has not
   learned even the mean yet, so it could not have shown a leak: that fails too. Run twice: with the
   CPU actors, and with the fast actors the long runs use, which score on the GPU where there is one.
4. Old 4p1d run. The code from before the generalist and today's code play the same 4p1d hands and
   train on them. Every hand and every loss must be the same.

With --net transformer, gates 1 to 3 run on a new transformer at its agreed start settings (no
transformer has trained yet, so gate 1 has no trained net to judge), and gate 4 runs as it is. Gate 2
checks the encoder, which both nets share; how the transformer reads a row is checked in
tests/test_transformer_net.py.

Exploration only (rule 2): dev seeds >= 10, no sealed deals.

Run from the repo root, on the laptop (a few minutes; about 20 for the transformer) or on teapot:
    PYTHONPATH=src .venv/bin/python scripts/generalist_gates.py
    PYTHONPATH=src .venv/bin/python scripts/generalist_gates.py --net transformer
Trains in fresh folders under scratch/ (gitignored), so runs/ is untouched. Writes
results/generalist_explore/checks/generalist_gates_fast_actor.json, or generalist_gates_transformer.json
for the transformer; the pilot's record, made before the fast actors dealt all six configs, is
generalist_gates.json beside it. Exits 1 if a gate fails.
"""

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

from evaluate_agents import REPO_ROOT, git_state
from exit_gates import (
    ACTORS,
    EPSILON,
    GATE_SEED,
    SCRATCH_DIR,
    SHUFFLE_JUDGED_UPDATES,
    SHUFFLE_MIN_RATIO,
    SHUFFLE_UPDATES,
    START_CHECKPOINT,
    START_LOSS_RANGE,
    START_LOSS_SAMPLES,
    move_text,
    view_from_game,
    view_from_row,
)
from play_human import action_text

import stacker.dmc
from stacker.cards import CONFIGS
from stacker.dmc import (
    actor_loop,
    collate_samples,
    hand_stream_name,
    load_checkpoint_net,
    self_play_hand,
    train,
    train_one_process,
)
from stacker.encode import (
    ACTION_CARDS,
    ACTION_PASS,
    CARDS_LEFT_BITS,
    HISTORY_WINDOW,
    MAX_PLAYERS,
    STATE_CARDS_LEFT,
)
from stacker.game import POINTS_BY_PLACE, apply_action, new_hand, observe
from stacker.net import QNet, q_loss
from stacker.sealed import config_name

# The one config the 300M net trained on, by number of players.
TRAINED_CONFIG = 4
# A new net answers a little off 0, so its loss is a little off the average squared score. The same
# margin as the untrained net's test (tests/test_net.py).
NEW_NET_LOSS_TOLERANCE = 0.1

# The last commit before the generalist changed the training code (piece 4).
OLD_COMMIT = "70be647"
# How much of the old 4p1d run is compared: hands of one actor, then updates of the one-process loop.
OLD_RUN_HANDS = 5
OLD_RUN_UPDATES = 5
OLD_RUN_SAMPLES_PER_UPDATE = 640

# Hands each fast actor keeps in play, as in the long runs.
LONG_RUN_ACTOR_HANDS = 16

# The shuffled-scores loss must end at most this far above the variance. The MLP ends at 1.005 to
# 1.008 of it; a net that has only begun to train sits far higher.
SHUFFLE_MAX_RATIO = 1.10

CHECKS_DIR = REPO_ROOT / "results/generalist_explore/checks"
MLP_RESULTS_PATH = CHECKS_DIR / "generalist_gates_fast_actor.json"
TRANSFORMER_RESULTS_PATH = CHECKS_DIR / "generalist_gates_transformer.json"
MOVE_ATTENTION_RESULTS_PATH = CHECKS_DIR / "generalist_gates_move_attention.json"


def loss_on(net, samples):
    """The net's loss on samples from self_play_hand, as a training update would measure it."""
    net_inputs, taken_index, returns = collate_samples(samples)
    with torch.no_grad():
        return float(q_loss(net(*net_inputs), taken_index, returns))


def start_loss_gate(start_net, new_net, history_window):
    """
    Gate 1: the first loss of a new net and of the 300M net, config by config.
    start_net: the 300M net, or None to judge the new net alone, which then plays the hands too.
    new_net: a QNet or a TransformerNet with random weights.
    history_window: int, the history length of the net that plays.
    Returns the gate's record, a dict with "passed".
    """
    record = {"samples_at_least": START_LOSS_SAMPLES}
    # The 300M net plays the hands, as it will at the start of the pilot.
    if start_net is None:
        playing_net = new_net
    else:
        playing_net = start_net
        record["range_4p1d"] = START_LOSS_RANGE
    passed = True
    for num_players in CONFIGS:
        # Both nets are scored on the same samples.
        samples = []
        hand_index = 0
        while len(samples) < START_LOSS_SAMPLES:
            # The actor number is the config's size, so no two configs share a hand's stream.
            hand_rng = random.Random(hand_stream_name(GATE_SEED, num_players, hand_index))
            state = new_hand(num_players, hand_rng)
            hand_samples, _ = self_play_hand(
                state, playing_net, EPSILON, hand_rng, history_window=history_window
            )
            samples.extend(hand_samples)
            hand_index += 1

        squared_scores = []
        scores = []
        for sample in samples:
            scores.append(sample[4])
            squared_scores.append(sample[4] ** 2)
        new_net_loss = loss_on(new_net, samples)
        always_zero_loss = float(np.mean(squared_scores))

        config_passed = abs(new_net_loss - always_zero_loss) < NEW_NET_LOSS_TOLERANCE
        config_record = {
            "hands": hand_index,
            "new_net_loss": new_net_loss,
            "always_zero_loss": always_zero_loss,
            # The loss of always answering the mean score, to read the 300M net's loss against.
            "score_variance": float(np.var(scores)),
        }
        if start_net is not None:
            start_net_loss = loss_on(start_net, samples)
            config_record["start_net_loss"] = start_net_loss
            if num_players == TRAINED_CONFIG:
                lowest, highest = START_LOSS_RANGE
                config_passed = config_passed and lowest <= start_net_loss <= highest
        config_record["passed"] = config_passed
        passed = passed and config_passed
        record[config_name(num_players)] = config_record
    record["passed"] = passed
    return record


def row_to_decode(net, num_players, history_window):
    """
    Plays dev hands until a move that is worth reading: a lap of moves behind it, a play on the table
    to beat, and a score above 0, so that a wrong seat or a lost score would show.
    net: the net in every seat. num_players: 3 to 8. history_window: int, its history length.
    Returns (hand_index, turn_index, row, trace, finish_order): which hand and which move of it, its
      training row, the hand's (seat, action) list and its finishing order.
    """
    hand_index = 0
    while True:
        hand_rng = random.Random(hand_stream_name(GATE_SEED, num_players, hand_index))
        state = new_hand(num_players, hand_rng)
        samples, trace = self_play_hand(
            state, net, EPSILON, hand_rng, history_window=history_window
        )
        for turn_index in range(num_players, len(trace)):
            # The move before was a play by another seat, so there is a play to beat.
            follows_a_play = action_text(trace[turn_index - 1][1]) != "pass"
            plays_cards = action_text(trace[turn_index][1]) != "pass"
            if follows_a_play and plays_cards and samples[turn_index][4] > 0:
                return hand_index, turn_index, samples[turn_index], trace, state.finish_order
        hand_index += 1


def cards_left_from_row(state_vector):
    """
    Cards left per seat, read back from a row's numbers.
    state_vector: float32 [STATE_DIM]. Its cards-left block is one row per slot, 0 = the seat itself,
      with one bit on at the number of cards left. A slot past the table has no bit on.
    Returns a text such as "+0: 9, +1: 13".
    """
    parts = []
    cards_left_rows = state_vector[STATE_CARDS_LEFT].reshape(MAX_PLAYERS, CARDS_LEFT_BITS)
    for slot in range(MAX_PLAYERS):
        if cards_left_rows[slot].sum() > 0:
            parts.append(f"+{slot}: {int(np.argmax(cards_left_rows[slot]))}")
    return ", ".join(parts)


def cards_left_from_game(observation):
    """The same text as cards_left_from_row, read from the game's own Observation."""
    num_players = len(observation.cards_left)
    parts = []
    for slot in range(num_players):
        seat = (observation.seat + slot) % num_players
        parts.append(f"+{slot}: {observation.cards_left[seat]}")
    return ", ".join(parts)


def decoded_row_gate(net, num_players, history_window):
    """
    Gate 2 for one config: a training row as cards, beside the same moment of the real game.
    net: the net in every seat. num_players: 3 to 8. history_window: int, its history length.
    Returns the gate's record, a dict with "passed": True when the row and the game agree.
    """
    hand_index, turn_index, row, trace, finish_order = row_to_decode(
        net, num_players, history_window
    )

    # The same deal again, walked to the moment of the move, gives the game's side.
    hand_rng = random.Random(hand_stream_name(GATE_SEED, num_players, hand_index))
    state = new_hand(num_players, hand_rng)
    for _, action in trace[:turn_index]:
        apply_action(state, action)
    observation = observe(state, trace[:turn_index])

    # The move's score from the game: 2 for first out, 1 for second, else 0.
    seat, played_action = trace[turn_index]
    game_score = 0.0
    for place, points in enumerate(POINTS_BY_PLACE):
        if finish_order[place] == seat:
            game_score = float(points)

    # One lap of the table: every seat's latest move is in it.
    row_view = view_from_row(row, moves_shown=num_players)
    row_view["cards_left"] = cards_left_from_row(row[0])
    row_view["played"] = move_text(row[3][0][ACTION_CARDS], row[3][0][ACTION_PASS])
    row_view["score"] = row[4]
    game_view = view_from_game(observation, moves_shown=num_players)
    game_view["cards_left"] = cards_left_from_game(observation)
    game_view["played"] = action_text(played_action)
    game_view["score"] = game_score
    return {
        "hand_stream": hand_stream_name(GATE_SEED, num_players, hand_index),
        "turn_index": turn_index,
        "from_row": row_view,
        "from_game": game_view,
        "passed": row_view == game_view,
    }


def transformer_train_settings(move_attention):
    """
    The arguments of stacker.dmc.train for a transformer at its agreed start settings, without the
    warmup: over a gate's few updates it would hold the learning rate near a tenth of the real one.
    move_attention: bool, True for the arm in which each legal move reads all the tokens.
    Returns a dict. The learner is on the GPU where there is one, as in the arms.
    """
    # Imported here and not at the top: gate 4 imports this file on the old code, which has no
    # transformer.
    from train_dmc import TRANSFORMER_START_SETTINGS

    from stacker.dmc import TRANSFORMER_SHAPE_KEYS

    shape = {}
    for key in TRANSFORMER_SHAPE_KEYS:
        shape[key] = TRANSFORMER_START_SETTINGS[key]
    shape["move_attention"] = move_attention
    # The arms train with 16-bit blocks on a GPU, so the gate does too. A laptop's CPU takes over a
    # minute per update that way, so there the gate checks the same net in 32 bits.
    learner_device = "cpu"
    half_precision_blocks = False
    if torch.cuda.is_available():
        learner_device = "cuda"
        half_precision_blocks = TRANSFORMER_START_SETTINGS["half_precision_blocks"]
    return {
        "transformer_shape": shape,
        "learning_rate": TRANSFORMER_START_SETTINGS["lr"],
        "optimizer": TRANSFORMER_START_SETTINGS["optimizer"],
        "weight_decay": TRANSFORMER_START_SETTINGS["weight_decay"],
        "max_grad_norm": TRANSFORMER_START_SETTINGS["max_grad_norm"],
        "samples_per_backward": TRANSFORMER_START_SETTINGS["samples_per_backward"],
        "half_precision_blocks": half_precision_blocks,
        "device": learner_device,
    }


def shuffle_gate(fast_actor, train_settings):
    """
    Gate 3: a new net trained on all six configs, scores shuffled inside every batch.
    fast_actor: True plays the hands with fast actors, False with actor_loop on the CPU.
    train_settings: dict, more arguments of stacker.dmc.train; {} trains the control MLP.
    Returns the gate's record, a dict with "passed".
    """
    SCRATCH_DIR.mkdir(exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="generalist_gates_", dir=SCRATCH_DIR))
    # The fast actors score where they will in the long runs, on the GPU. The laptop has none.
    actor_device = "cpu"
    if torch.cuda.is_available():
        actor_device = "cuda:0"
    train(
        GATE_SEED,
        ACTORS,
        run_dir,
        SHUFFLE_UPDATES,
        checkpoint_every=SHUFFLE_UPDATES,
        epsilon=EPSILON,
        shuffle_control=True,
        mixed_configs=True,
        fast_actor=fast_actor,
        actor_hands=LONG_RUN_ACTOR_HANDS,
        actor_devices=(actor_device,),
        **train_settings,
    )
    log_lines = []
    with open(run_dir / "log.jsonl") as log_file:
        for line in log_file:
            log_lines.append(json.loads(line))

    # The first updates are left out: a new net starts far from the mean score, and its loss needs
    # about 50 updates to come down to the variance.
    loss_sum = 0.0
    variance_sum = 0.0
    for line in log_lines[-SHUFFLE_JUDGED_UPDATES:]:
        loss_sum += line["loss"]
        variance_sum += line["return_variance"]
    ratio = loss_sum / variance_sum
    # A config with no samples would make this a check of fewer than six.
    samples_by_config = log_lines[-1]["samples_by_config"]
    # actor_loop always plays on the CPU, whatever the fast actors would use.
    if not fast_actor:
        actor_device = "cpu"
    return {
        "actor_device": actor_device,
        "loss_over_variance": ratio,
        "minimum": SHUFFLE_MIN_RATIO,
        "maximum": SHUFFLE_MAX_RATIO,
        "updates": SHUFFLE_UPDATES,
        "judged_updates": SHUFFLE_JUDGED_UPDATES,
        "samples_by_config": samples_by_config,
        "passed": SHUFFLE_MIN_RATIO <= ratio <= SHUFFLE_MAX_RATIO
        and min(samples_by_config.values()) > 0,
    }


class ActorStopped(Exception):
    """Raised by HandCollector to end actor_loop, which never returns by itself."""


class HandCollector:
    """Stands in for the actors' sample queue: keeps OLD_RUN_HANDS hands, then stops the actor."""

    def __init__(self):
        self.hands = []

    def put(self, queued_item):
        # The samples are the fourth part of what an actor queues. Today's actors pack them; the old
        # code, which this file runs too, queues them as a plain list and has no unpack_hand.
        hand = queued_item[3]
        if not isinstance(hand, list):
            hand = stacker.dmc.unpack_hand(hand)
        self.hands.append(hand)
        if len(self.hands) == OLD_RUN_HANDS:
            raise ActorStopped


def print_4p1d_run():
    """
    Plays and trains a short 4p1d run and prints a JSON line that names it: a hash of every number in
    one actor's hands, and each update's loss and gradient norm. old_run_gate calls this in a process
    of its own, once per version of the code, so it uses nothing the old version lacks.
    """
    torch.manual_seed(GATE_SEED)
    collector = HandCollector()
    try:
        actor_loop(0, GATE_SEED, QNet(), collector, EPSILON, HISTORY_WINDOW)
    except ActorStopped:
        pass
    digest = hashlib.sha256()
    for hand in collector.hands:
        for state_vector, history, history_mask, taken_action, hand_return in hand:
            for array in (state_vector, history, history_mask, taken_action):
                digest.update(array.tobytes())
            digest.update(str(hand_return).encode())
    updates = train_one_process(GATE_SEED, OLD_RUN_UPDATES, OLD_RUN_SAMPLES_PER_UPDATE)
    run = {"hands_sha256": digest.hexdigest(), "updates": updates, "code": stacker.dmc.__file__}
    print(json.dumps(run))


def run_4p1d_with(source_dir):
    """
    Runs print_4p1d_run on one version of the training code. source_dir: path of its src/ folder.
    Returns what it printed, a dict.
    """
    environment = dict(os.environ)
    # src/ first, so `stacker` is the version asked for; scripts/ holds this file.
    environment["PYTHONPATH"] = os.pathsep.join([str(source_dir), str(REPO_ROOT / "scripts")])
    finished = subprocess.run(
        [sys.executable, "-c", "import generalist_gates; generalist_gates.print_4p1d_run()"],
        env=environment,
        capture_output=True,
        text=True,
        check=True,
    )
    run = json.loads(finished.stdout.splitlines()[-1])
    # Two runs of the same code would always agree, so the check needs the version it asked for.
    if not Path(run["code"]).resolve().is_relative_to(Path(source_dir).resolve()):
        raise RuntimeError(f"meant to run {source_dir}, but ran {run['code']}")
    return run


def old_run_gate():
    """
    Gate 4: the same short 4p1d run on the code of OLD_COMMIT and on today's.
    Returns the gate's record, a dict with "passed".
    """
    with tempfile.TemporaryDirectory() as old_dir:
        # Unpacks the old commit's src/ into a folder of its own; the repo's files stay as they are.
        archive = subprocess.run(
            ["git", "archive", OLD_COMMIT, "src"], cwd=REPO_ROOT, capture_output=True, check=True
        )
        subprocess.run(["tar", "-x", "-C", old_dir], input=archive.stdout, check=True)
        old_run = run_4p1d_with(Path(old_dir) / "src")
    new_run = run_4p1d_with(REPO_ROOT / "src")

    same_hands = old_run["hands_sha256"] == new_run["hands_sha256"]
    same_updates = old_run["updates"] == new_run["updates"]
    return {
        "old_commit": OLD_COMMIT,
        "hands": OLD_RUN_HANDS,
        "same_hands": same_hands,
        "old_updates_loss_and_gradient_norm": old_run["updates"],
        "new_updates_loss_and_gradient_norm": new_run["updates"],
        "passed": same_hands and same_updates,
    }


def main():
    # Here and not at the top for the same reason as in transformer_train_settings.
    from stacker.dmc import NET_MLP, NET_TRANSFORMER, build_net

    parser = argparse.ArgumentParser(description="The generalist's slow gates.")
    parser.add_argument(
        "--net",
        choices=(NET_MLP, NET_TRANSFORMER),
        default=NET_MLP,
        help="the kind of net gates 1 to 3 run on",
    )
    parser.add_argument(
        "--move-attention", action="store_true", help="the transformer with move attention"
    )
    args = parser.parse_args()
    net_kind = args.net
    if args.move_attention and net_kind != NET_TRANSFORMER:
        parser.error(f"--move-attention needs --net {NET_TRANSFORMER}")

    # Read before the gates run, so the record names the code they ran on.
    commit, uncommitted_changes = git_state()
    if net_kind == NET_TRANSFORMER:
        train_settings = transformer_train_settings(args.move_attention)
        start_net = None
        torch.manual_seed(GATE_SEED)
        new_net, history_window = build_net(
            {
                "net": NET_TRANSFORMER,
                "history_window": HISTORY_WINDOW,
                **train_settings["transformer_shape"],
            }
        )
        playing_net = new_net
        start_checkpoint = None
        results_path = TRANSFORMER_RESULTS_PATH
        if args.move_attention:
            results_path = MOVE_ATTENTION_RESULTS_PATH
    else:
        train_settings = {}
        with open(START_CHECKPOINT.parent / "config.json") as file:
            start_config = json.load(file)
        start_net, history_window = load_checkpoint_net(START_CHECKPOINT, start_config)
        torch.manual_seed(GATE_SEED)
        new_net = QNet(
            width=start_config["width"],
            hidden_layers=start_config["hidden_layers"],
            history_hidden=start_config["history_hidden"],
        )
        playing_net = start_net
        start_checkpoint = str(START_CHECKPOINT.relative_to(REPO_ROOT))
        results_path = MLP_RESULTS_PATH

    start_loss = start_loss_gate(start_net, new_net, history_window)
    for num_players in CONFIGS:
        losses = start_loss[config_name(num_players)]
        print(
            f"{config_name(num_players)} start loss: new net {losses['new_net_loss']:.3f} "
            f"(always answering 0: {losses['always_zero_loss']:.3f}; "
            f"score variance: {losses['score_variance']:.3f})"
        )
        if start_net is not None:
            print(f"{config_name(num_players)} start loss: 300M net {losses['start_net_loss']:.3f}")
    print(f"start loss passed: {start_loss['passed']}")

    decoded_rows = {}
    decoded_passed = True
    for num_players in CONFIGS:
        decoded_row = decoded_row_gate(playing_net, num_players, history_window)
        decoded_rows[config_name(num_players)] = decoded_row
        decoded_passed = decoded_passed and decoded_row["passed"]
        for field in decoded_row["from_row"]:
            print(f"{config_name(num_players)} {field}")
            print(f"  from the row:  {decoded_row['from_row'][field]}")
            print(f"  from the game: {decoded_row['from_game'][field]}")
    print(f"rows as cards passed: {decoded_passed}")

    shuffle = shuffle_gate(fast_actor=False, train_settings=train_settings)
    print(f"shuffled loss / variance: {shuffle['loss_over_variance']:.3f}")
    print(f"shuffled scores passed: {shuffle['passed']}")
    fast_shuffle = shuffle_gate(fast_actor=True, train_settings=train_settings)
    print(
        f"shuffled loss / variance, fast actors on {fast_shuffle['actor_device']}: "
        f"{fast_shuffle['loss_over_variance']:.3f}"
    )
    print(f"shuffled scores passed, fast actors: {fast_shuffle['passed']}")

    old_run = old_run_gate()
    print(f"old 4p1d run unchanged: {old_run['passed']}")

    shuffles_passed = shuffle["passed"] and fast_shuffle["passed"]
    passed = start_loss["passed"] and decoded_passed and shuffles_passed and old_run["passed"]
    record = {
        "gate": "Generalist gates on all six configs (stage plan generalist_explore, piece 7b)",
        "net": net_kind,
        "train_settings": train_settings,
        "start_checkpoint": start_checkpoint,
        "seed": GATE_SEED,
        "start_loss": start_loss,
        "decoded_rows": decoded_rows,
        "shuffled_scores": shuffle,
        "shuffled_scores_fast_actors": fast_shuffle,
        "old_4p1d_run": old_run,
        "passed": passed,
        "git_commit": commit,
        "uncommitted_changes": uncommitted_changes,
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    with open(results_path, "w") as file:
        json.dump(record, file, indent=2, ensure_ascii=False)
    print(f"wrote {results_path}")
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
