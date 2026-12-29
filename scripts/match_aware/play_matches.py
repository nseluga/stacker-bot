"""
Plays one net through many whole matches and saves one row per match (stage plan `specialist_arms`,
step 3, piece 12). It judges nothing: read_arms.py reads the rows and applies the plan's rules.

How it works:
  1. Match m has the same cards for every net, so two nets are later compared match by match.
  2. A run is tested as the average of its last checkpoints, because one checkpoint can be lucky. The
     checkpoints take turns: with three, match 0 goes to the first, 1 to the second, 2 to the third,
     3 to the first again. Every net follows the same order, so a match always compares nets of the
     same age.
  3. The tested net plays each match from every seat and with the rivals in every order, 12 plays in
     all. They share cards, so they are averaged into one row.
  4. Matches are cut into small parts, and each process takes the next part when it is free.

--points-only makes a match net pick by its points guess alone. A match net differs from its control in
two ways: it picks by a blend, and it sees the scores. This switch takes away the first, which shows how
much of a gain the blend caused.

Run from the repo root:
    PYTHONPATH=src .venv/bin/python scripts/match_aware/play_matches.py \\
        --run runs/specialist/<run> --table nets --matches 4000
Output, in results/specialist/runs/<run>/: a .csv with one row per match, and a .json with the settings.
"""

import argparse
import csv
import functools
import json
import sys
import time
from multiprocessing import get_context
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_agents import DEV_SEED_MIN, RESULTS_ROOT, git_state, run_results_dir
from evaluate_checkpoints import (
    MIXED_TABLE_NET,
    MIXED_TABLES,
    field_net_agent,
    listed_net_checkpoints,
    mixed_table_field,
)
from train_dmc import RUNS_DIR

from stacker.dmc import checkpoint_agent, load_checkpoint_net
from stacker.evaluate import match_table_results
from stacker.net import HEAD_MATCH, OUTPUT_POINTS

RESULTS_DIR = RESULTS_ROOT / "specialist"

# The two tables of the match test. The styles table has one seat for a net: the 60M net, as in every
# earlier test on that table.
TABLES = ("nets", "styles")
STYLES_NET_RUN = RUNS_DIR / "4p1d_dmc_teapot_a24_u18750_seed20"
STYLES_NET_CHECKPOINT = 18750

# An arm's checkpoints after 24M, 28M and 32M decisions.
ARM_CHECKPOINTS = (7500, 8750, 10000)
# The deals of the arms' first test. Other seeds are taken: 50 by the loss weight test and earlier
# checks, 52 by the 60M arms' test, 53 by the recheck of the finalists.
MATCH_SEED = 51

MATCHES_PER_TASK = 10
NUM_WORKERS = 6

ROW_FIELDS = ("match", "checkpoint", "wins", "elo", "points", "hands")


def checkpoint_path_of(run_dir, updates):
    """The file of a run's checkpoint after `updates` updates."""
    return run_dir / f"checkpoint_{updates:06d}.pt"


def read_config(run_dir):
    """The settings a run was trained with: its config.json as a dict."""
    with open(run_dir / "config.json") as config_file:
        return json.load(config_file)


def load_tested_agent(run_dir, updates, points_only):
    """
    One checkpoint of the tested run, as an agent(observation, actions, rng) -> one of actions.
    points_only: True makes a match net pick by its points guess alone. Raises ValueError for a plain
      net, which has only the points guess: the switch would do nothing.
    """
    net, history_window = load_checkpoint_net(
        checkpoint_path_of(run_dir, updates), read_config(run_dir)
    )
    if points_only:
        if net.head != HEAD_MATCH:
            raise ValueError(f"{run_dir.name} is a plain net; it already picks by points only")
        # The net picks the move with the highest blended guess. All the weight on points leaves the
        # Elo and win guesses out of the pick; the net still sees the scores.
        net.match_blend.zero_()
        net.match_blend[OUTPUT_POINTS] = 1.0
    return functools.partial(checkpoint_agent, net, history_window)


def rival_agents(table):
    """The three rivals of a table (a key of MIXED_TABLES), as a list of 3 agents in seat order."""
    styles_net = None
    if MIXED_TABLE_NET in MIXED_TABLES[table]:
        styles_net = field_net_agent(
            checkpoint_path_of(STYLES_NET_RUN, STYLES_NET_CHECKPOINT), read_config(STYLES_NET_RUN)
        )
    listed_nets = []
    for path, config in listed_net_checkpoints(table):
        listed_nets.append(field_net_agent(path, config))
    return mixed_table_field(table, styles_net, listed_nets)


def play_part(task):
    """
    Plays one part of the matches, inside a worker process.
    task: (match_indices, run_dir, checkpoints, table, seed, points_only); the last five as run_matches
      takes them, match_indices a range of match numbers.
    Returns one dict per match with the keys ROW_FIELDS, in the order of match_indices.
    """
    match_indices, run_dir, checkpoints, table, seed, points_only = task
    # One thread per process: the processes already fill the cores.
    torch.set_num_threads(1)

    agents = []
    for updates in checkpoints:
        agents.append(load_tested_agent(run_dir, updates, points_only))
    rivals = rival_agents(table)

    rows = []
    for match_index in match_indices:
        # The match's own number decides whose turn it is, so the split into parts cannot change it.
        turn = match_index % len(checkpoints)
        results = match_table_results([match_index], agents[turn], rivals, seed)
        rows.append({"match": match_index, "checkpoint": checkpoints[turn], **results[0]})
    return rows


def run_matches(num_matches, run_dir, checkpoints, table, seed, points_only, workers):
    """
    Plays matches 0 to num_matches - 1 on several processes.
    run_dir: Path of the tested run. checkpoints: its checkpoints in updates, which take turns.
    table: a key of MIXED_TABLES. seed: names the deals. points_only: as load_tested_agent takes it.
    Returns one dict per match with the keys ROW_FIELDS, in match order.
    """
    tasks = []
    for first_match in range(0, num_matches, MATCHES_PER_TASK):
        last_match = min(first_match + MATCHES_PER_TASK, num_matches)
        match_indices = range(first_match, last_match)
        tasks.append((match_indices, run_dir, checkpoints, table, seed, points_only))

    # "spawn" starts each process fresh, so none inherits torch's threads. imap gives the parts back
    # in the order of tasks, whichever ends first, so row i is match i.
    rows = []
    with get_context("spawn").Pool(workers) as pool:
        for part_rows in pool.imap(play_part, tasks):
            rows.extend(part_rows)
            print(f"{len(rows)} of {num_matches} matches", file=sys.stderr, flush=True)
    return rows


def result_path(run_name, checkpoints, table, seed, num_matches, points_only):
    """The .csv that holds these matches. Its name states every setting that changes the rows."""
    name = f"{run_name}_matches_{table}_n{num_matches}_seed{seed}_ckpt"
    checkpoint_texts = []
    for updates in checkpoints:
        checkpoint_texts.append(str(updates))
    name += "-".join(checkpoint_texts)
    if points_only:
        name += "_points-only"
    return run_results_dir(RESULTS_DIR, run_name) / (name + ".csv")


def check_request(run_dir, checkpoints, seed, points_only, output_path):
    """
    Refuses a wrong request before any match is played. Raises SystemExit for a seed kept for confirm
    runs, a missing checkpoint, --points-only on a plain net, or a result that is already saved.
    """
    if seed < DEV_SEED_MIN:
        raise SystemExit(f"use a seed of {DEV_SEED_MIN} or more; 0-2 are test seeds, got {seed}")
    for updates in checkpoints:
        path = checkpoint_path_of(run_dir, updates)
        if not path.exists():
            raise SystemExit(f"{path} not found")
    if points_only and read_config(run_dir).get("head") != HEAD_MATCH:
        raise SystemExit(f"--points-only needs a match net; {run_dir.name} is a plain net")
    if output_path.exists():
        raise SystemExit(f"{output_path} is already saved; move it aside to play it again")


def parse_args():
    """The command line: the run, the table, and how many matches to play."""
    parser = argparse.ArgumentParser(description="Play a net through whole matches.")
    parser.add_argument("--run", type=Path, required=True, help="the tested run's folder")
    parser.add_argument("--table", choices=TABLES, required=True, help="the three rivals")
    parser.add_argument("--matches", type=int, required=True)
    parser.add_argument("--checkpoints", type=int, nargs="+", default=list(ARM_CHECKPOINTS))
    parser.add_argument("--seed", type=int, default=MATCH_SEED, help="names the deals")
    parser.add_argument("--points-only", action="store_true", help="pick by the points guess alone")
    parser.add_argument("--workers", type=int, default=NUM_WORKERS)
    parser.add_argument("--output", type=Path, help="the .csv to write, instead of the usual file")
    return parser.parse_args()


def main():
    """Plays the matches, saves the rows and the settings, and prints the averages."""
    args = parse_args()
    # A path like "runs/x/" or "." has no usable last part until it is made absolute.
    run_dir = args.run.resolve()
    output_path = args.output
    if output_path is None:
        output_path = result_path(
            run_dir.name, args.checkpoints, args.table, args.seed, args.matches, args.points_only
        )
    check_request(run_dir, args.checkpoints, args.seed, args.points_only, output_path)

    # Read before the matches: a commit made during a long run is not the code that played it.
    commit, uncommitted_changes = git_state()
    start = time.perf_counter()
    rows = run_matches(
        args.matches, run_dir, args.checkpoints, args.table, args.seed, args.points_only, args.workers
    )
    seconds = time.perf_counter() - start

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", newline="") as rows_file:
        writer = csv.DictWriter(rows_file, fieldnames=ROW_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    config = read_config(run_dir)
    settings = {
        "run": run_dir.name,
        # What kind of net this is, so the reading can check that each file is the arm it is named as.
        # A plain net has neither setting, and both are saved as null.
        "match_blend": config.get("match_blend"),
        "win_loss_weight": config.get("win_loss_weight"),
        "checkpoints": args.checkpoints,
        "table": args.table,
        "matches": args.matches,
        "match_seed": args.seed,
        "points_only": args.points_only,
        "workers": args.workers,
        "seconds": round(seconds, 1),
        "git_commit": commit,
        "uncommitted_changes": uncommitted_changes,
        # The commit the training run recorded: the code that made the checkpoints.
        "run_git_commit": config["git_commit"],
    }
    with open(output_path.with_suffix(".json"), "w") as settings_file:
        json.dump(settings, settings_file, indent=2)

    for measure in ("wins", "elo", "points", "hands"):
        total = 0.0
        for row in rows:
            total += row[measure]
        print(f"{measure} per match: {total / len(rows):.4f}")
    print(f"{len(rows)} matches in {seconds:.0f} s; wrote {output_path}")


if __name__ == "__main__":
    main()
