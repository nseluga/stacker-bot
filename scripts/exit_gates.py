"""
The ExIt arm's gates that need the 300M net or minutes of training (stage plan specialist_arms,
step 2, piece 6b). The fast ones are in tests/test_exit_gates.py. All must pass before the arm
trains on teapot.

1. Start loss. The arm carries on from the 300M net, so its first loss, extra rows included, must
   look like that net's loss at the end of its own training (about 0.29). Far above means the net
   did not load or the scores are wrong. Far below means the scores are degenerate.
2. One row as cards. An extra row is turned back from numbers into cards and printed beside the
   same moment read from the game itself. The two must agree, and a person reads the result.
3. Shuffled scores. A new net trains with ExIt on while each batch's scores are dealt out again at
   random, so there is nothing to learn. The best it can do is answer the mean score every time,
   and the loss of that answer is the variance of the scores. A lower loss is a loss measured
   wrongly, or rows that can see each other.

Exploration only (rule 2): dev seeds >= 10, no sealed deals.

Run from the repo root, on the laptop, about 90 seconds:
    PYTHONPATH=src .venv/bin/python scripts/exit_gates.py
Trains in fresh folders under scratch/ (gitignored), so runs/ is untouched. Writes
results/specialist/checks/exit_gates.json. Exits 1 if a gate fails.
"""

import json
import random
import sys
import tempfile
from pathlib import Path

import numpy as np

from evaluate_agents import REPO_ROOT, git_state
from play_human import action_text, cards_text

from stacker.cards import BAD_DECK, GOOD_DECK, Card
from stacker.dmc import (
    NUM_PLAYERS,
    hand_stream_name,
    load_checkpoint_net,
    net_config_of,
    self_play_hand,
    train,
)
from stacker.encode import (
    ACTION_CARDS,
    ACTION_PASS,
    CARD_GRID_SHAPE,
    GOOD_CHANNEL,
    MOVE_CARDS,
    MOVE_PASS,
    MOVE_SEAT,
    STATE_HAND,
    STATE_LEADING,
    STATE_TABLE,
    STATE_UNSEEN,
    unseen_cards,
)
from stacker.game import POINTS_BY_PLACE, apply_action, legal_actions, new_hand, observe

# The net the arm and its control start from (decision log 2026-12-23, "where each one starts").
START_CHECKPOINT = (
    REPO_ROOT
    / "runs/specialist/4p1d_dmc_teapot_a24_u93750_seed20_width1024-adam-lr3e-4"
    / "checkpoint_093750.pt"
)
# A dev seed the arm does not train on (it uses 24).
GATE_SEED = 10
ACTORS = 6
# The arm's exploration rate.
EPSILON = 0.01

# Start loss: samples it is averaged over, and the agreed range (the net's own late loss is 0.29).
START_LOSS_SAMPLES = 12_800
START_LOSS_RANGE = (0.21, 0.38)

# Shuffled scores: a run at the control settings, like the 2026-11-17 shuffle control. That run's
# loss sat at the variance from about update 50. The same run with real scores was at 0.66 of it
# over updates 101-150.
SHUFFLE_UPDATES = 150
SHUFFLE_JUDGED_UPDATES = 50
SHUFFLE_MIN_RATIO = 0.95

# How many of the latest moves the printed row shows: one lap of the table.
MOVES_SHOWN = 4
LEADING_TEXT = "nothing, leads"

RESULTS_PATH = REPO_ROOT / "results/specialist/checks/exit_gates.json"
SCRATCH_DIR = REPO_ROOT / "scratch"


def logged_exit_run(num_updates, **train_settings):
    """
    Trains with ExIt on in a fresh folder under scratch/.
    num_updates: int. train_settings: any other arguments of stacker.dmc.train.
    Returns the run's log, a list with one dict per update.
    """
    SCRATCH_DIR.mkdir(exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="exit_gates_", dir=SCRATCH_DIR))
    train(
        GATE_SEED,
        ACTORS,
        run_dir,
        num_updates,
        checkpoint_every=num_updates,
        epsilon=EPSILON,
        exit_arm=True,
        **train_settings,
    )
    log_lines = []
    with open(run_dir / "log.jsonl") as log_file:
        for line in log_file:
            log_lines.append(json.loads(line))
    return log_lines


def start_loss_gate(start_config):
    """
    Gate 1: the 300M net's loss on ExIt's own rows. start_config: that net's run config, a dict.
    Returns the gate's record, a dict with "passed".
    """
    # The first logged loss is measured before the update changes the weights, so one update is
    # enough to read it.
    net_config = net_config_of(start_config)
    first_line = logged_exit_run(
        1,
        samples_per_update=START_LOSS_SAMPLES,
        optimizer=start_config["optimizer"],
        learning_rate=start_config["learning_rate"],
        width=net_config["width"],
        hidden_layers=net_config["hidden_layers"],
        history_hidden=net_config["history_hidden"],
        history_window=net_config["history_window"],
        start_checkpoint=str(START_CHECKPOINT),
    )[0]
    lowest, highest = START_LOSS_RANGE
    in_range = lowest <= first_line["loss"] <= highest
    # No extra rows would mean ExIt was off, and the loss would say nothing about it.
    has_extra_rows = first_line["extra_rows_total"] > 0
    return {
        "loss": first_line["loss"],
        "range": START_LOSS_RANGE,
        "samples": START_LOSS_SAMPLES,
        "extra_rows": first_line["extra_rows_total"],
        "passed": in_range and has_extra_rows,
    }


def cards_in_grid(flat_grid):
    """
    The inverse of encode.card_grid. flat_grid: float32 [104], a card grid (deck channel, suit,
    rank) laid flat. Returns the list of Cards whose cell is 1.
    """
    cards = []
    for channel, suit, rank in np.argwhere(flat_grid.reshape(CARD_GRID_SHAPE) == 1.0):
        deck = BAD_DECK
        if channel == GOOD_CHANNEL:
            deck = GOOD_DECK
        cards.append(Card(int(rank), int(suit), deck))
    return cards


def move_text(cards_block, pass_flag):
    """
    An encoded move as text: its cards, or "pass".
    cards_block: float32 [104], the move's card grid laid flat. pass_flag: 1.0 for a pass.
    """
    if pass_flag == 1.0:
        return "pass"
    return cards_text(cards_in_grid(cards_block))


def view_from_row(sample, moves_shown=MOVES_SHOWN):
    """
    What a training row says the seat saw, read back from its numbers only.
    sample: one row in self_play_hand's form. moves_shown: int, how many of the latest moves to give.
    Returns a dict of texts: hand, unseen, to_beat, last_moves.
    """
    state_vector, history, history_mask, _, _ = sample
    to_beat = LEADING_TEXT
    if state_vector[STATE_LEADING] == 0.0:
        to_beat = cards_text(cards_in_grid(state_vector[STATE_TABLE][ACTION_CARDS]))

    # The latest move is the last row. Padding rows, where the mask is False, are left out.
    last_moves = []
    for row, is_real in zip(history[-moves_shown:], history_mask[-moves_shown:]):
        if is_real:
            slot = int(np.argmax(row[MOVE_SEAT]))
            last_moves.append(f"+{slot}: {move_text(row[MOVE_CARDS], row[MOVE_PASS])}")
    return {
        "hand": cards_text(cards_in_grid(state_vector[STATE_HAND])),
        "unseen": cards_text(cards_in_grid(state_vector[STATE_UNSEEN])),
        "to_beat": to_beat,
        "last_moves": ", ".join(last_moves),
    }


def view_from_game(observation, moves_shown=MOVES_SHOWN):
    """
    The same four texts as view_from_row, read from the game's own Observation. A mover is shown
    by its slot: +0 is the seat itself, +1 the next seat to act after it.
    """
    num_players = len(observation.cards_left)
    to_beat = LEADING_TEXT
    if observation.table is not None:
        to_beat = action_text(observation.table)
    last_moves = []
    for seat, action in observation.history[-moves_shown:]:
        # Counted here, not with the encoder's relative_slot, so a mistake in that one shows.
        slot = (seat - observation.seat) % num_players
        last_moves.append(f"+{slot}: {action_text(action)}")
    return {
        "hand": cards_text(observation.hand),
        "unseen": cards_text(unseen_cards(observation)),
        "to_beat": to_beat,
        "last_moves": ", ".join(last_moves),
    }


def extra_row_with_other_score(net, history_window):
    """
    Plays dev hands with ExIt on until a tried move ends in another score than the move really
    played, so that a mix-up of the two would show.
    net: the QNet in every seat. history_window: int, its history length.
    Returns (hand_index, turn_index, extra_row, played_row, trace, finish_order): which hand and
      which move of it, the two rows, the hand's (seat, action) list and its finishing order.
    """
    hand_index = 0
    while True:
        stream_name = hand_stream_name(GATE_SEED, 0, hand_index)
        hand_rng = random.Random(stream_name)
        state = new_hand(NUM_PLAYERS, hand_rng)
        samples, trace = self_play_hand(
            state,
            net,
            EPSILON,
            hand_rng,
            history_window=history_window,
            exit_rng=random.Random(stream_name + ":exit"),
        )
        # The played rows come first, one per move, then the extra rows. An extra row belongs to
        # the played row with the same view.
        for extra_row in samples[len(trace) :]:
            for turn_index in range(len(trace)):
                played_row = samples[turn_index]
                same_state = np.array_equal(played_row[0], extra_row[0])
                same_history = np.array_equal(played_row[1], extra_row[1])
                if same_state and same_history and played_row[4] != extra_row[4]:
                    return hand_index, turn_index, extra_row, played_row, trace, state.finish_order
        hand_index += 1


def decoded_row_gate(start_config):
    """
    Gate 2: one extra row as cards, beside the same moment of the real game.
    start_config: the 300M net's run config, a dict.
    Returns the gate's record, a dict with "passed": True when the row and the game agree on the
      view, the played move and its score, and the tried move is another legal move.
    """
    net, history_window = load_checkpoint_net(START_CHECKPOINT, start_config)
    hand_index, turn_index, extra_row, played_row, trace, finish_order = (
        extra_row_with_other_score(net, history_window)
    )

    # The same deal again, walked to the moment of the choice, gives the game's side.
    hand_rng = random.Random(hand_stream_name(GATE_SEED, 0, hand_index))
    state = new_hand(NUM_PLAYERS, hand_rng)
    for _, action in trace[:turn_index]:
        apply_action(state, action)
    observation = observe(state, trace[:turn_index])
    legal_texts = []
    for action in legal_actions(state):
        legal_texts.append(action_text(action))

    # The played move's score from the game: 2 for first out, 1 for second, else 0.
    seat, played_action = trace[turn_index]
    game_score = 0.0
    for place, points in enumerate(POINTS_BY_PLACE):
        if finish_order[place] == seat:
            game_score = float(points)

    row_view = view_from_row(extra_row)
    game_view = view_from_game(observation)
    played_move = played_row[3][0]
    tried_move = extra_row[3][0]
    played_text = move_text(played_move[ACTION_CARDS], played_move[ACTION_PASS])
    tried_text = move_text(tried_move[ACTION_CARDS], tried_move[ACTION_PASS])
    played_matches = played_text == action_text(played_action) and played_row[4] == game_score
    tried_is_another_move = tried_text in legal_texts and tried_text != played_text
    return {
        "hand_stream": hand_stream_name(GATE_SEED, 0, hand_index),
        "turn_index": turn_index,
        "view_from_row": row_view,
        "view_from_game": game_view,
        "played": {"move": played_text, "score": played_row[4]},
        "played_from_game": {"move": action_text(played_action), "score": game_score},
        "tried": {"move": tried_text, "score": extra_row[4]},
        "legal_moves": legal_texts,
        "passed": row_view == game_view and played_matches and tried_is_another_move,
    }


def shuffle_gate():
    """
    Gate 3: a new net, ExIt on, scores shuffled inside every batch.
    Returns the gate's record, a dict with "passed".
    """
    log_lines = logged_exit_run(SHUFFLE_UPDATES, shuffle_control=True)
    # The first updates are left out: a new net starts far from the mean score, and its loss needs
    # about 50 updates to come down to the variance.
    judged_lines = log_lines[-SHUFFLE_JUDGED_UPDATES:]
    loss_sum = 0.0
    variance_sum = 0.0
    for line in judged_lines:
        loss_sum += line["loss"]
        variance_sum += line["return_variance"]
    ratio = loss_sum / variance_sum
    extra_rows = log_lines[-1]["extra_rows_total"]
    return {
        "loss_over_variance": ratio,
        "minimum": SHUFFLE_MIN_RATIO,
        "updates": SHUFFLE_UPDATES,
        "judged_updates": SHUFFLE_JUDGED_UPDATES,
        "samples": log_lines[-1]["samples_total"],
        "extra_rows": extra_rows,
        "passed": ratio >= SHUFFLE_MIN_RATIO and extra_rows > 0,
    }


def main():
    # Read before the gates run, so the record names the code they ran on.
    commit, uncommitted_changes = git_state()
    with open(START_CHECKPOINT.parent / "config.json") as file:
        start_config = json.load(file)

    start_loss = start_loss_gate(start_config)
    print(f"start loss: {start_loss['loss']:.4f}, allowed {START_LOSS_RANGE}")
    print(f"start loss passed: {start_loss['passed']}")

    decoded_row = decoded_row_gate(start_config)
    for field in decoded_row["view_from_row"]:
        print(f"{field}, from the row:  {decoded_row['view_from_row'][field]}")
        print(f"{field}, from the game: {decoded_row['view_from_game'][field]}")
    print(f"played, from the row:  {decoded_row['played']}")
    print(f"played, from the game: {decoded_row['played_from_game']}")
    print(f"tried: {decoded_row['tried']}")
    print(f"decoded row passed: {decoded_row['passed']}")

    shuffle = shuffle_gate()
    print(f"shuffled loss / variance: {shuffle['loss_over_variance']:.3f}")
    print(f"shuffled scores passed: {shuffle['passed']}")

    passed = start_loss["passed"] and decoded_row["passed"] and shuffle["passed"]
    record = {
        "gate": "ExIt gates with the 300M net (stage plan specialist_arms, step 2, piece 6b)",
        "start_checkpoint": str(START_CHECKPOINT.relative_to(REPO_ROOT)),
        "seed": GATE_SEED,
        "start_loss": start_loss,
        "decoded_row": decoded_row,
        "shuffled_scores": shuffle,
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
