"""
Chooses how much the win error counts in the match arms' loss (stage plan `specialist_arms`, step 3,
piece 11; decision log 2026-12-25, "Match-aware arm: win's loss weight is tested on arm B first" and
"Loss weight test: 0.7 also needs an error at least 0.002 lower").

A match net gives three guesses for a move: the hand's points, its Elo change and its win change. The
loss adds their squared errors. Win's targets spread the most, so its error is the largest part and may
crowd points out of the layers the three share. Arm B is trained twice, with win's error counted at 1
and at 0.7. This script asks which of the two guesses better.

How it works:
  1. The 300M net plays new matches in all four seats, so neither tested net made the hands.
  2. For every move played, each tested net guesses the hand's result. Moves are picked by the blend of
     the three guesses, so the measure is the squared error of the blended guess. Points error or win
     error alone would mislead: a smaller win weight should help one and hurt the other.
  3. A run's error is its average over three checkpoints.
  4. 0.7 is chosen only if its error passes two checks. The 95% interval of (0.7 minus 1) lies wholly
     below 0; whole matches are resampled, because the hands of one match depend on each other. And
     the error is at least 0.002 lower: the interval covers luck in the matches, not luck in training,
     and two runs with the same settings also end up a little apart.

Run from the repo root:
    PYTHONPATH=src .venv/bin/python scripts/match_aware/loss_weight_test.py --dry-run
    PYTHONPATH=src .venv/bin/python scripts/match_aware/loss_weight_test.py \\
        --full-weight-run runs/specialist/<B at 1> --lower-weight-run runs/specialist/<B at 0.7>
The dry run reads two older plain nets instead. It shows how wide the interval is, which sets the
number of matches before either B is read. It chooses nothing.
Output: results/specialist/checks/loss_weight_test.json, or loss_weight_dry_run.json for a dry run.
"""

import argparse
import json
import random
import sys
from multiprocessing import get_context
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_agents import REPO_ROOT, RESULTS_ROOT, git_state
from train_dmc import check_against_base

from stacker.dmc import collate_samples, load_checkpoint_net, net_config_of, self_play_hand
from stacker.evaluate import bootstrap_ci
from stacker.game import new_hand
from stacker.match_model import (
    NUM_SEATS,
    POINTS_TO_WIN,
    SCORE_CAP,
    START_SCORES,
    final_win_shares,
    scores_after_hand,
)
from stacker.net import (
    HEAD_MATCH,
    OUTPUT_ELO,
    OUTPUT_POINTS,
    OUTPUT_WIN,
    QNet,
    load_plain_weights,
)

CHECKS_DIR = RESULTS_ROOT / "specialist" / "checks"
TEST_OUTPUT = CHECKS_DIR / "loss_weight_test.json"
DRY_RUN_OUTPUT = CHECKS_DIR / "loss_weight_dry_run.json"

RUNS_DIR = REPO_ROOT / "runs" / "specialist"
# The 300M net, which plays the hands. It plays as in training: 1% random moves.
PLAYER_RUN = RUNS_DIR / "4p1d_dmc_teapot_a24_u93750_seed20_width1024-adam-lr3e-4"
PLAYER_CHECKPOINT = 93750
PLAYER_EPSILON = 0.01
# Moves picked by the points guess alone: exactly the plain net's play. The blend weights are always in
# the order points, Elo, win.
POINTS_ONLY_BLEND = (1.0, 0.0, 0.0)

# A checkpoint's number is the updates done, 3,200 rows each: 24M, 28M and 32M rows.
TEST_CHECKPOINTS = (7500, 8750, 10000)

# The dry run's two nets: the ExIt arm and its control, both 120M rows on from the 300M net.
DRY_RUN_FULL = RUNS_DIR / "4p1d_dmc_teapot_a24_u56250_seed24_exit-control"
DRY_RUN_LOWER = RUNS_DIR / "4p1d_dmc_teapot_a24_u37500_seed24_exit"
DRY_RUN_CHECKPOINTS = (35000, 36250, 37500)
ARM_B_BLEND = (0.5, 0.0, 0.5)

FULL_WEIGHT = 1.0
LOWER_WEIGHT = 0.7
# How much lower 0.7's blended error must be, about 0.5% of it. One run's error moves between its own
# checkpoints by up to about 0.002, so a smaller gap could be luck in training.
MINIMUM_GAIN = 0.002
# The settings the two B runs may differ in; device is where the learner ran.
FREE_KEYS = {"arm", "win_loss_weight", "device"}

MATCH_SEED = 50
NUM_MATCHES = 2000
MATCHES_PER_TASK = 10
NUM_WORKERS = 6

BLENDED = "blended"
# Each output's own error is reported beside the blended one, and is not part of the rule.
OUTPUT_COLUMNS = {"points": OUTPUT_POINTS, "elo": OUTPUT_ELO, "win": OUTPUT_WIN}
MEASURES = (BLENDED, *OUTPUT_COLUMNS)


def load_as_match_net(run_dir, updates, plain_blend):
    """
    One checkpoint as a match net, in eval mode.
    run_dir: Path of the run. updates: int, the checkpoint's number.
    plain_blend: the blend given to a plain net, which has none; a match net keeps its own.
    Returns (net, history_window). A plain net's weights are copied into a new match net, whose points
    guess is the plain net's Q and whose Elo and win guesses are that Q shifted to their level.
    """
    with open(run_dir / "config.json") as config_file:
        config = json.load(config_file)
    net, history_window = load_checkpoint_net(run_dir / f"checkpoint_{updates:06d}.pt", config)
    if net.head == HEAD_MATCH:
        return net, history_window

    net_config = net_config_of(config)
    match_net = QNet(
        width=net_config["width"],
        hidden_layers=net_config["hidden_layers"],
        history_hidden=net_config["history_hidden"],
        head=HEAD_MATCH,
        match_blend=plain_blend,
    )
    load_plain_weights(match_net, net)
    match_net.eval()
    return match_net, history_window


def held_out_match(player_net, history_window, match_index):
    """
    Plays one whole match with player_net in all four seats.
    player_net: a match net. history_window: int, the moves of history each decision is encoded with.
    match_index: int, names the match's cards and random moves.
    Returns the match's samples in play order, as self_play_hand gives them: each holds the decision as
    the net sees it (match scores included), the move played, and the three targets that move earned.
    """
    samples = []
    scores = START_SCORES
    hands_played = 0
    while final_win_shares(scores, POINTS_TO_WIN, SCORE_CAP) is None:
        # A name no training run and no match test uses, so these cards are new to every net and are
        # not the cards the arms are later compared on.
        hand_rng = random.Random(f"loss-weight:{MATCH_SEED}:{match_index}:{hands_played}")
        state = new_hand(NUM_SEATS, hand_rng)
        # The net reads the scores, and the Elo and win targets are the change from these scores.
        state.match_scores = list(scores)
        hand_samples, _trace = self_play_hand(
            state, player_net, PLAYER_EPSILON, hand_rng, history_window
        )
        samples.extend(hand_samples)
        scores = scores_after_hand(scores, state.finish_order[0], state.finish_order[1])
        hands_played += 1
    return samples


def summed_errors(net, samples):
    """
    How wrong a net's guesses were about the moves played, added over the decisions.
    net: a match net. samples: list of B samples from a match net's self_play_hand.
    Returns {measure: float}, one sum of B squared errors for each of MEASURES.
    """
    net_inputs, _taken_index, targets = collate_samples(samples)  # targets [B, 3]
    state, history, history_mask, actions, _action_mask = net_inputs
    with torch.no_grad():
        # A sample keeps only the move that was played, so there is one action per decision.
        outputs = net.head_outputs(state, history, history_mask, actions)[:, 0, :]  # [B, 3]
        misses = outputs - targets  # [B, 3]
        # Blended guess minus blended result is the same as the blend of the three misses. Misses in
        # opposite directions cancel here, as they do when the net picks a move.
        blended_misses = (misses * net.match_blend).sum(dim=1)  # [B]

    errors = {BLENDED: float((blended_misses**2).sum())}
    for measure, column in OUTPUT_COLUMNS.items():
        errors[measure] = float((misses[:, column] ** 2).sum())
    return errors


def score_matches(task):
    """
    Plays some matches and scores both runs on them: the work of one process.
    task: (match_indices, run_dirs, checkpoints): the matches, the two runs' folders as strings, and
      the checkpoints each run's error is averaged over.
    Returns one dict per match: "decisions", how many there were, and "errors", a list with each run's
    summed_errors averaged over its checkpoints, in the order of run_dirs.
    """
    match_indices, run_dirs, checkpoints = task
    # One thread each: the processes already fill the cores.
    torch.set_num_threads(1)
    player_net, history_window = load_as_match_net(PLAYER_RUN, PLAYER_CHECKPOINT, POINTS_ONLY_BLEND)

    nets_of_runs = []
    for run_dir in run_dirs:
        run_nets = []
        for updates in checkpoints:
            net, net_window = load_as_match_net(Path(run_dir), updates, ARM_B_BLEND)
            # The samples are encoded once, for every net.
            if net_window != history_window:
                raise ValueError(f"{run_dir}: history window {net_window}, not {history_window}")
            run_nets.append(net)
        nets_of_runs.append(run_nets)

    rows = []
    for match_index in match_indices:
        samples = held_out_match(player_net, history_window, match_index)
        errors_of_runs = []
        for run_nets in nets_of_runs:
            averages = dict.fromkeys(MEASURES, 0.0)
            for net in run_nets:
                errors = summed_errors(net, samples)
                for measure in MEASURES:
                    averages[measure] += errors[measure] / len(run_nets)
            errors_of_runs.append(averages)
        rows.append({"decisions": len(samples), "errors": errors_of_runs})
    return rows


def compare_runs(rows, measure):
    """
    The two runs' errors per decision on one measure, and the gap between them.
    rows: score_matches' dicts, one per match, with the weight 1 run first. measure: one of MEASURES.
    Returns a dict: full_weight and lower_weight, each run's mean squared error; gap, lower minus full
    (below 0 means weight 0.7 guesses better); low and high, the gap's 95% interval.
    """
    total_decisions = 0
    full_total = 0.0
    lower_total = 0.0
    for row in rows:
        full_errors, lower_errors = row["errors"]
        total_decisions += row["decisions"]
        full_total += full_errors[measure]
        lower_total += lower_errors[measure]

    # Every match's summed gap is divided by the same number, the average match length. The mean over
    # matches is then the mean over decisions, so a long match counts for as many as it has.
    decisions_per_match = total_decisions / len(rows)
    match_gaps = []
    for row in rows:
        full_errors, lower_errors = row["errors"]
        match_gaps.append((lower_errors[measure] - full_errors[measure]) / decisions_per_match)

    # The seed names the measure, so the interval comes out the same on every run.
    gap, low, high = bootstrap_ci(match_gaps, random.Random(f"loss-weight:{measure}"))
    return {
        "full_weight": full_total / total_decisions,
        "lower_weight": lower_total / total_decisions,
        "gap": gap,
        "low": low,
        "high": high,
    }


def choose_weight(blended_comparison):
    """
    The rule set before arm B was trained: 0.7 only if it is better by a clear and large enough gap,
    otherwise 1.
    blended_comparison: compare_runs' dict for BLENDED. Returns the win loss weight to use.
    """
    # The first check rules out luck in the matches, the second luck in training.
    gap_is_clear = blended_comparison["high"] < 0.0
    gap_is_large_enough = blended_comparison["gap"] <= -MINIMUM_GAIN
    if gap_is_clear and gap_is_large_enough:
        return LOWER_WEIGHT
    else:
        return FULL_WEIGHT


def check_run_pair(full_config, lower_config):
    """
    Refuses two runs that are not arm B at win weight 1 and arm B at 0.7, alike in all else.
    full_config, lower_config: the runs' config.json, loaded. Raises SystemExit.
    """
    # Runs given in the wrong order would turn the verdict round.
    for config, expected_weight in ((full_config, FULL_WEIGHT), (lower_config, LOWER_WEIGHT)):
        if config.get("win_loss_weight") != expected_weight:
            raise SystemExit(
                f"expected win_loss_weight {expected_weight}, got {config.get('win_loss_weight')}"
            )
        if config.get("match_blend") != list(ARM_B_BLEND):
            raise SystemExit(f"expected arm B's blend {ARM_B_BLEND}, got {config.get('match_blend')}")
    check_against_base(lower_config, full_config, FREE_KEYS)


def parse_args():
    """The command line: two runs, or --dry-run; and how many matches and processes to use."""
    parser = argparse.ArgumentParser(description="Choose the win error's weight in the match loss.")
    parser.add_argument("--full-weight-run", type=Path, help="arm B's run folder, win weight 1")
    parser.add_argument("--lower-weight-run", type=Path, help="arm B's run folder, win weight 0.7")
    parser.add_argument("--dry-run", action="store_true", help="read two older nets; choose nothing")
    parser.add_argument("--matches", type=int, default=NUM_MATCHES)
    parser.add_argument("--workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--output", type=Path, help="where to write, instead of the usual file")
    args = parser.parse_args()

    runs_given = args.full_weight_run is not None and args.lower_weight_run is not None
    any_run_given = args.full_weight_run is not None or args.lower_weight_run is not None
    if args.dry_run and any_run_given:
        parser.error("--dry-run picks its own two runs")
    if not args.dry_run and not runs_given:
        parser.error("give --full-weight-run and --lower-weight-run, or --dry-run")
    return args


def main():
    """Plays the matches, compares the two runs, and prints and saves the errors and the verdict."""
    args = parse_args()
    if args.dry_run:
        run_dirs = (DRY_RUN_FULL, DRY_RUN_LOWER)
        checkpoints = DRY_RUN_CHECKPOINTS
        output_path = DRY_RUN_OUTPUT
    else:
        run_dirs = (args.full_weight_run, args.lower_weight_run)
        checkpoints = TEST_CHECKPOINTS
        output_path = TEST_OUTPUT
        configs = []
        for run_dir in run_dirs:
            with open(run_dir / "config.json") as config_file:
                configs.append(json.load(config_file))
        check_run_pair(*configs)
    if args.output is not None:
        output_path = args.output

    run_dir_texts = []
    for run_dir in run_dirs:
        run_dir_texts.append(str(run_dir))
    tasks = []
    for first_match in range(0, args.matches, MATCHES_PER_TASK):
        last_match = min(first_match + MATCHES_PER_TASK, args.matches)
        tasks.append((range(first_match, last_match), run_dir_texts, checkpoints))

    # imap gives the parts back in the order of tasks, so row i is match i.
    rows = []
    with get_context("spawn").Pool(args.workers) as pool:
        for task_rows in pool.imap(score_matches, tasks):
            rows.extend(task_rows)
            print(f"{len(rows)} of {args.matches} matches", file=sys.stderr, flush=True)

    comparisons = {}
    for measure in MEASURES:
        comparison = compare_runs(rows, measure)
        comparisons[measure] = comparison
        print(
            f"{measure}: {comparison['full_weight']:.5f} and {comparison['lower_weight']:.5f}, gap "
            f"{comparison['gap']:+.5f} [{comparison['low']:+.5f}, {comparison['high']:+.5f}]"
        )

    commit, uncommitted_changes = git_state()
    decisions = 0
    for row in rows:
        decisions += row["decisions"]
    record = {
        "full_weight_run": run_dirs[0].name,
        "lower_weight_run": run_dirs[1].name,
        "checkpoints": checkpoints,
        "matches": args.matches,
        "match_seed": MATCH_SEED,
        "decisions": decisions,
        "comparisons": comparisons,
        "git_commit": commit,
        "uncommitted_changes": uncommitted_changes,
    }
    if not args.dry_run:
        record["win_loss_weight"] = choose_weight(comparisons[BLENDED])
        print(f"win loss weight to use: {record['win_loss_weight']}")
    with open(output_path, "w") as output_file:
        json.dump(record, output_file, indent=2)
    print(f"wrote {output_path}")


if __name__ == "__main__":
    main()
