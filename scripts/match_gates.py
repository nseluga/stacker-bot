"""
The match-aware arms' gates that need the 300M net or minutes of training (stage plan
specialist_arms, step 3, piece 14b). The fast ones are in tests/test_match_gates.py. All must pass
before an arm trains on teapot.

1. Old code against new. The arms are compared with the ExIt control, which an older version of the
   code trained. That is fair only if today's code trains a plain net exactly as the old code did.
   Both versions play the same hands and make the same updates, and every hand and every final
   weight must be identical.
2. Start loss. A match net starts as a copy of the 300M net: its points output is that net's guess,
   and its Elo and win outputs are that guess minus 0.75, the average points of a seat. So the error
   of each output on fresh hands is known roughly in advance (the ranges are in the stage plan).
   Too high means the net or the 0.75 shift is missing. Too low means the targets are degenerate.
3. One row as cards. A row from the middle of a match is turned back from numbers into cards, match
   scores and targets, and printed beside the same moment of the real match. The two must agree,
   and a person reads the result.
4. Shuffled targets. A new match net trains while each batch's targets are dealt out again at
   random, so there is nothing to learn. The best it can do is answer each target's average. A
   lower loss is a loss measured wrongly, or rows that can see each other.

Exploration only (rule 2): dev seeds >= 10, no sealed deals.

Run from the repo root, on the laptop:
    PYTHONPATH=src .venv/bin/python scripts/match_gates.py
Takes a little over a minute. Trains in fresh folders under scratch/ (gitignored), so runs/ is
untouched. Writes results/specialist/checks/match_gates.json. Exits 1 if a gate fails.
"""

import io
import json
import os
import random
import subprocess
import sys
import tarfile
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
    START_LOSS_SAMPLES,
    move_text,
    view_from_game,
    view_from_row,
)
from play_human import action_text

from stacker.dmc import (
    MATCH_ELO_TABLE,
    MATCH_WIN_TABLE,
    NUM_PLAYERS,
    actor_loop,
    collate_samples,
    hand_stream_name,
    net_config_of,
    self_play_hand,
    train,
    unpack_hand,
)
from stacker.encode import ACTION_CARDS, ACTION_PASS, MATCH_PLAYERS, MATCH_SCORE_BITS, STATE_DIM
from stacker.game import apply_action, new_hand, observe
from stacker.match_model import ELO_TARGET_SCALE, POINTS_TO_WIN, WIN_TARGET_SCALE
from stacker.net import HEAD_MATCH, QNet

# The version of the code that trained the ExIt control, which is the arms' control too.
CONTROL_COMMIT = "07a2813"
PLAIN_RUN_SCRIPT = REPO_ROOT / "scripts/plain_training_run.py"

# Arm B's blend, half points and half win. At the start every blend picks the same moves, because
# the three outputs are the same guess, shifted.
GATE_BLEND = (0.5, 0.0, 0.5)
OUTPUT_NAMES = ("points", "elo", "win")
# Allowed squared error of each output at the start (stage plan, set before the gates ran).
START_ERROR_RANGES = {"points": (0.21, 0.38), "elo": (0.25, 0.45), "win": (0.55, 0.95)}

# How near a decoded target must be to the one worked out from the game: rounding only.
TARGET_TOLERANCE = 1e-6

RESULTS_PATH = REPO_ROOT / "results/specialist/checks/match_gates.json"


def gate_folder():
    """Makes and returns a fresh folder under scratch/, a Path."""
    SCRATCH_DIR.mkdir(exist_ok=True)
    return Path(tempfile.mkdtemp(prefix="match_gates_", dir=SCRATCH_DIR))


def plain_run(source_dir):
    """
    Runs scripts/plain_training_run.py on one version of the code, in a process of its own.
    source_dir: Path, that version's src/ folder. Returns the record it printed, a dict.
    """
    run_env = dict(os.environ)
    run_env["PYTHONPATH"] = str(source_dir)
    finished = subprocess.run(
        [sys.executable, str(PLAIN_RUN_SCRIPT), str(START_CHECKPOINT), str(GATE_SEED)],
        env=run_env,
        stdout=subprocess.PIPE,
        text=True,
        check=True,
    )
    record = json.loads(finished.stdout)
    # The same version run twice would always agree, and the gate would pass without a test.
    if not Path(record["code"]).is_relative_to(source_dir):
        raise RuntimeError(f"meant to run the code in {source_dir}, ran {record['code']}")
    return record


def old_code_gate():
    """
    Gate 1: a plain net plays and trains the same on the control's code and on today's.
    Returns the gate's record, a dict with "passed".
    """
    # git archive writes the old src/ out without touching the working tree or the branches.
    old_folder = gate_folder()
    archive = subprocess.run(
        ["git", "archive", CONTROL_COMMIT, "src"], cwd=REPO_ROOT, stdout=subprocess.PIPE, check=True
    )
    with tarfile.open(fileobj=io.BytesIO(archive.stdout)) as old_source:
        old_source.extractall(old_folder, filter="data")

    old_run = plain_run(old_folder / "src")
    new_run = plain_run(REPO_ROOT / "src")
    same_hands = old_run["hands"] == new_run["hands"]
    same_losses = old_run["losses"] == new_run["losses"]
    same_weights = old_run["final_weights"] == new_run["final_weights"]
    # Weights that never moved would be equal too, and would say nothing about training.
    weights_moved = new_run["final_weights"] != new_run["start_weights"]
    return {
        "control_commit": CONTROL_COMMIT,
        "hands": len(new_run["hands"]),
        "updates": len(new_run["losses"]),
        "same_hands": same_hands,
        "same_losses": same_losses,
        "same_final_weights": same_weights,
        "weights_moved": weights_moved,
        "passed": same_hands and same_losses and same_weights and weights_moved,
    }


def match_run(num_updates, **train_settings):
    """
    Trains a match net in a fresh folder under scratch/.
    num_updates: int. train_settings: any other arguments of stacker.dmc.train.
    Returns (run_dir, log_lines): the folder, a Path, and the run's log, one dict per update.
    """
    run_dir = gate_folder()
    train(
        GATE_SEED,
        ACTORS,
        run_dir,
        num_updates,
        checkpoint_every=num_updates,
        epsilon=EPSILON,
        head=HEAD_MATCH,
        match_blend=GATE_BLEND,
        **train_settings,
    )
    log_lines = []
    with open(run_dir / "log.jsonl") as log_file:
        for line in log_file:
            log_lines.append(json.loads(line))
    return run_dir, log_lines


def starting_match_net(start_config):
    """
    The match net an arm starts from, as train itself builds it from the 300M net: taken from the
    checkpoint a one-update run saves before its update.
    start_config: the 300M net's run config, a dict.
    Returns the QNet.
    """
    net_config = net_config_of(start_config)
    net_sizes = {
        "width": net_config["width"],
        "hidden_layers": net_config["hidden_layers"],
        "history_hidden": net_config["history_hidden"],
    }
    run_dir, _ = match_run(
        1,
        optimizer=start_config["optimizer"],
        learning_rate=start_config["learning_rate"],
        history_window=net_config["history_window"],
        start_checkpoint=str(START_CHECKPOINT),
        **net_sizes,
    )
    net = QNet(head=HEAD_MATCH, match_blend=GATE_BLEND, **net_sizes)
    net.load_state_dict(torch.load(run_dir / "checkpoint_000000.pt", weights_only=True))
    return net


class EnoughRows(Exception):
    """Raised by KeepingQueue to end actor_loop, which never returns by itself."""


class KeepingQueue:
    """
    Stands in for the actors' sample queue. hands keeps each hand's samples, in the order played.
    Raises EnoughRows once START_LOSS_SAMPLES rows have come in.
    """

    def __init__(self):
        self.hands = []
        self.num_rows = 0

    def put(self, item):
        samples = unpack_hand(item[3])
        self.hands.append(samples)
        self.num_rows += len(samples)
        if self.num_rows >= START_LOSS_SAMPLES:
            raise EnoughRows


def played_hands(net, history_window):
    """
    Plays whole matches through actor_loop, as one training process does, with no training.
    Returns a list with one entry per hand: its samples, in self_play_hand's form.
    """
    queue = KeepingQueue()
    # actor_loop sets torch to one thread; the setting is put back for the gates that follow.
    threads_before = torch.get_num_threads()
    try:
        actor_loop(0, GATE_SEED, net, queue, EPSILON, history_window)
    except EnoughRows:
        pass
    finally:
        torch.set_num_threads(threads_before)
    return queue.hands


def start_loss_gate(net, hands):
    """
    Gate 2: how far each output of the starting net is from its target, on fresh hands.
    net: the starting match net. hands: played_hands' output.
    Returns the gate's record, a dict with "passed".
    """
    rows = []
    for samples in hands:
        rows += samples
    net_inputs, _, targets = collate_samples(rows)
    state, history, history_mask, actions, _ = net_inputs
    with torch.no_grad():
        outputs = net.head_outputs(state, history, history_mask, actions)[:, 0, :]  # [rows, 3]
    mean_squared_errors = ((outputs - targets) ** 2).mean(dim=0).tolist()  # [3]

    errors = {}
    all_in_range = True
    for name, error in zip(OUTPUT_NAMES, mean_squared_errors, strict=True):
        lowest, highest = START_ERROR_RANGES[name]
        errors[name] = error
        if not lowest <= error <= highest:
            all_in_range = False
    return {
        "squared_errors": errors,
        "ranges": START_ERROR_RANGES,
        "samples": len(rows),
        "hands": len(hands),
        "passed": all_in_range,
    }


def scores_after_points(scores, finish_order):
    """
    The match scores after a hand, by the match rule written out here rather than by match_model's
    functions, so that a mistake there would show. scores: four ints. finish_order: seats, first out
    first. Returns (new_scores, match_over).
    """
    new_scores = list(scores)
    new_scores[finish_order[0]] += 2
    new_scores[finish_order[1]] += 1
    # First to 6 wins, unless somebody is level with them: then play goes on.
    highest_first = sorted(new_scores, reverse=True)
    match_over = highest_first[0] >= POINTS_TO_WIN and highest_first[0] > highest_first[1]
    return new_scores, match_over


def mid_match_hand(net, history_window):
    """
    Plays the same hands as played_hands, keeping the scores here, up to the first hand that would
    show a mix-up of seats: four different match scores, and a seat other than 0 going out second
    (its 1 point is no other seat's).
    Returns (hand_index, scores, trace, finish_order): the hand, the scores it was played at in
      seat order, its (seat, action) list and its finishing order.
    """
    scores = [0] * NUM_PLAYERS
    hand_index = 0
    while True:
        hand_rng = random.Random(hand_stream_name(GATE_SEED, 0, hand_index))
        state = new_hand(NUM_PLAYERS, hand_rng)
        state.match_scores = list(scores)
        _, trace = self_play_hand(state, net, EPSILON, hand_rng, history_window)
        if len(set(scores)) == NUM_PLAYERS and state.finish_order[1] != 0:
            return hand_index, scores, trace, state.finish_order
        scores, match_over = scores_after_points(scores, state.finish_order)
        if match_over:
            scores = [0] * NUM_PLAYERS
        hand_index += 1


def scores_from_row(state_vector):
    """
    The four match scores in a row's state, the seat's own first, read back from their cells: each
    seat has one row of cells, with a 1 in the cell of its score.
    """
    score_rows = state_vector[STATE_DIM:].reshape(MATCH_PLAYERS, MATCH_SCORE_BITS)
    scores = []
    for score_row in score_rows:
        marked_cells = np.flatnonzero(score_row)
        if len(marked_cells) != 1:
            raise ValueError(f"a seat has {len(marked_cells)} scores marked, not 1")
        scores.append(int(marked_cells[0]))
    return scores


def decoded_row_gate(net, history_window, hands):
    """
    Gate 3: one row from the middle of a match, beside the same moment of the real match.
    net: the starting match net. hands: played_hands' output, the rows that training would get.
    Returns the gate's record, a dict with "passed": True when the row and the game agree on the
      cards, the scores, the move and the three targets.
    """
    hand_index, scores, trace, finish_order = mid_match_hand(net, history_window)
    seat = finish_order[1]

    # The first move this seat made in the second half of the hand: few cards left to read.
    turn_index = len(trace) // 2
    while trace[turn_index][0] != seat:
        turn_index += 1

    # The game's side: the same deal, walked to that moment.
    hand_rng = random.Random(hand_stream_name(GATE_SEED, 0, hand_index))
    state = new_hand(NUM_PLAYERS, hand_rng)
    for _, action in trace[:turn_index]:
        apply_action(state, action)
    game_view = view_from_game(observe(state, trace[:turn_index]))
    game_scores = []
    for slot in range(NUM_PLAYERS):
        game_scores.append(scores[(seat + slot) % NUM_PLAYERS])

    # What the hand did for this seat: its chance to win the match and its expected rating change,
    # looked up at the scores before the hand and after it.
    scores_before = tuple(scores)
    scores_after = tuple(scores_after_points(scores, finish_order)[0])
    win_before = MATCH_WIN_TABLE[scores_before][seat]
    win_after = MATCH_WIN_TABLE[scores_after][seat]
    elo_before = MATCH_ELO_TABLE[scores_before][seat]
    elo_after = MATCH_ELO_TABLE[scores_after][seat]
    game_targets = [
        1.0,
        ELO_TARGET_SCALE * (elo_after - elo_before),
        WIN_TARGET_SCALE * (win_after - win_before),
    ]

    row = hands[hand_index][turn_index]
    row_view = view_from_row(row)
    row_scores = scores_from_row(row[0])
    row_targets = list(row[4])
    row_move = move_text(row[3][0][ACTION_CARDS], row[3][0][ACTION_PASS])
    game_move = action_text(trace[turn_index][1])
    targets_match = np.allclose(row_targets, game_targets, rtol=0.0, atol=TARGET_TOLERANCE)
    return {
        "hand_stream": hand_stream_name(GATE_SEED, 0, hand_index),
        "seat": seat,
        "turn_index": turn_index,
        "from_row": {**row_view, "move": row_move, "scores": row_scores, "targets": row_targets},
        "from_game": {**game_view, "move": game_move, "scores": game_scores, "targets": game_targets},
        "scores_in_seat_order": {"before": scores_before, "after": scores_after},
        "win_chance": {"before": win_before, "after": win_after},
        "expected_rating_change": {"before": elo_before, "after": elo_after},
        "passed": (
            row_view == game_view
            and row_move == game_move
            and row_scores == game_scores
            and bool(targets_match)
        ),
    }


def shuffle_gate():
    """
    Gate 4: a new match net, with the targets shuffled inside every batch.
    Returns the gate's record, a dict with "passed".
    """
    _, log_lines = match_run(SHUFFLE_UPDATES, shuffle_control=True)
    # The first updates are left out: a new net starts far from the average targets, and its loss
    # needs about 50 updates to come down to the loss of answering them every time.
    loss_sum = 0.0
    no_learning_sum = 0.0
    for line in log_lines[-SHUFFLE_JUDGED_UPDATES:]:
        loss_sum += line["loss"]
        no_learning_sum += line["return_variance"]
    ratio = loss_sum / no_learning_sum
    return {
        "loss_over_no_learning_loss": ratio,
        "minimum": SHUFFLE_MIN_RATIO,
        "updates": SHUFFLE_UPDATES,
        "judged_updates": SHUFFLE_JUDGED_UPDATES,
        "samples": log_lines[-1]["samples_total"],
        "passed": ratio >= SHUFFLE_MIN_RATIO,
    }


def main():
    # Read before the gates run, so the record names the code they ran on.
    commit, uncommitted_changes = git_state()
    with open(START_CHECKPOINT.parent / "config.json") as file:
        start_config = json.load(file)
    history_window = net_config_of(start_config)["history_window"]

    old_code = old_code_gate()
    print(f"old code against new: {old_code['hands']} hands, {old_code['updates']} updates")
    print(f"same hands: {old_code['same_hands']}, same weights: {old_code['same_final_weights']}")
    print(f"old code against new passed: {old_code['passed']}")

    net = starting_match_net(start_config)
    hands = played_hands(net, history_window)
    start_loss = start_loss_gate(net, hands)
    for name in OUTPUT_NAMES:
        error = start_loss["squared_errors"][name]
        print(f"start loss, {name}: {error:.4f}, allowed {START_ERROR_RANGES[name]}")
    print(f"start loss passed: {start_loss['passed']}")

    decoded_row = decoded_row_gate(net, history_window, hands)
    for field in decoded_row["from_row"]:
        print(f"{field}, from the row:  {decoded_row['from_row'][field]}")
        print(f"{field}, from the game: {decoded_row['from_game'][field]}")
    print(f"scores in seat order: {decoded_row['scores_in_seat_order']}, seat {decoded_row['seat']}")
    print(f"win chance: {decoded_row['win_chance']}")
    print(f"expected rating change: {decoded_row['expected_rating_change']}")
    print(f"decoded row passed: {decoded_row['passed']}")

    shuffle = shuffle_gate()
    print(f"shuffled loss / no-learning loss: {shuffle['loss_over_no_learning_loss']:.3f}")
    print(f"shuffled targets passed: {shuffle['passed']}")

    passed = (
        old_code["passed"]
        and start_loss["passed"]
        and decoded_row["passed"]
        and shuffle["passed"]
    )
    record = {
        "gate": "match-aware gates with the 300M net (stage plan specialist_arms, step 3, piece 14b)",
        "start_checkpoint": str(START_CHECKPOINT.relative_to(REPO_ROOT)),
        "seed": GATE_SEED,
        "blend": GATE_BLEND,
        "old_code": old_code,
        "start_loss": start_loss,
        "decoded_row": decoded_row,
        "shuffled_targets": shuffle,
        "passed": passed,
        "git_commit": commit,
        "uncommitted_changes": uncommitted_changes,
    }
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(RESULTS_PATH, "w") as file:
        json.dump(record, file, indent=2, ensure_ascii=False)
    print(f"wrote {RESULTS_PATH}")
    if not passed:
        sys.exit(1)


if __name__ == "__main__":
    main()
