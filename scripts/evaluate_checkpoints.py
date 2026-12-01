"""
Learning curve of one training run: each saved checkpoint played against fixed field agents on
dev deals (stage plan specialist_explore, stage 4 piece 8; spec part 14, equation 15).

Exploration only (rule 2): dev seeds ≥ 10. There is no path to the sealed deals here.

Run from the repo root, e.g. every checkpoint of a run against random and greedy:
    PYTHONPATH=src .venv/bin/python scripts/evaluate_checkpoints.py --run <run-name>
Reads runs/<slug>/<run-name>/ (config.json and checkpoint_*.pt); --slug names the milestone,
default specialist_explore (M3), e.g. --slug specialist for M4. Writes, under
results/<slug>/runs/<run-name>/, three files named
<run-name>_eval_dev_n<deals>_seed<seed>:
    .csv         the curve, one row per (checkpoint, field): checkpoint (updates done), samples
                 (training samples seen), field, mean, ci_low, ci_high, standard_deviation,
                 seconds
    _deals.csv   one row per (checkpoint, field, deal): the paired difference of that deal.
                 Every checkpoint plays the same deals, so two can be compared deal by deal.
    .json        the arguments, git state now, and the training run's own commit
A rerun with the same run, deals and seed replaces the three files. With --checkpoints the
name ends _ckpt<numbers>, so scoring a few checkpoints never replaces the full curve.
"""

import argparse
import csv
import functools
import json
import os
import random
import statistics
import time
from pathlib import Path

import torch
from evaluate_agents import (AGENTS, DEV_SEED_MIN, RESULTS_ROOT, git_state, run_results_dir,
                             select_deals)
from train_dmc import DEFAULT_SLUG, RUN_SLUGS, RUNS_DIR, slug_runs_dir

from stacker.dmc import choose_action
from stacker.encode import HISTORY_WINDOW, encode_decision
from stacker.evaluate import bootstrap_ci, mixed_table_differences, paired_differences
from stacker.net import (
    DEFAULT_HIDDEN_LAYERS,
    DEFAULT_HISTORY_HIDDEN,
    DEFAULT_MLP_WIDTH,
    HEAD_MSE,
    QNet,
)

# Evaluation plays the net's best action on every turn: no random moves (equation 15).
EVAL_EPSILON = 0.0

# The format: the checkpoint holds seat 0 at rotation 0 and the field agent the other seats
# (1v3 at four players). paired_differences plays every rotation of it.
TEST_SEATS = (0,)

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

# The mixed tables (stage 5, "Mixed table"; decision log 2026-11-26, generalization tables):
# the three field seats hold one agent each, never the test net's own copy. A seat is one of:
#   an AGENTS name (a scripted bot);
#   MIXED_TABLE_NET, the seat that --field-run's net takes;
#   a (run name, checkpoint updates) pair, a net the table itself names (listed_net_checkpoints).
# A table's result is labelled MIXED_PREFIX + its name.
MIXED_TABLE_NET = "net"
MIXED_TABLES = {
    # Two scripted styles and a learned net from outside the comparison (the 60M seed-20 net).
    "styles": ("heuristic", "greedy", MIXED_TABLE_NET),
    # No learned net: whether the test net beats weak and scripted play when no net is there.
    "weak": ("random", "greedy", "heuristic"),
    # Three learned nets, slight variations of one another, all RMSprop, so none is in the Adam
    # comparison (decision log 2026-11-28, chair and the learned-net table): W1024 lr 3e-4,
    # W512 lr 3e-4 and the 300M control, each at its final checkpoint. The nets are named here,
    # not on the command line, so "mixed-nets" always means these same three opponents.
    "nets": (
        ("4p1d_dmc_teapot_a24_u37500_seed20_width1024-lr3e-4", 37500),
        ("4p1d_dmc_teapot_a24_u37500_seed20_lr3e-4", 37500),
        ("4p1d_dmc_teapot_a24_u93750_seed20", 93750),
    ),
}
MIXED_PREFIX = "mixed-"

# Results sit under the same slug as the runs they score. RESULTS_DIR is M3's, read by plot_arms.
RESULTS_DIR = RESULTS_ROOT / DEFAULT_SLUG


def load_checkpoint_net(path, config):
    """
    Builds the net a checkpoint file holds, at the sizes its run used, ready to play.
    path: a checkpoint_<updates done>.pt written by stacker.dmc.train (a QNet state_dict).
    config: the run's config.json, loaded.
    Returns (net, history_window): a QNet on the CPU, in eval mode, and the number of history
      moves its decisions must be encoded with.
    A config with none of NET_CONFIG_KEYS is from before stage 5 and gets the control's values.
    Raises ValueError for a config with some of the keys but not all: a stage 5 config always
    has every one, so a gap is a broken record, never filled in.
    """
    missing = []
    for key in NET_CONFIG_KEYS:
        if key not in config:
            missing.append(key)
    if len(missing) == len(NET_CONFIG_KEYS):
        net_config = CONTROL_NET_CONFIG
    elif missing:
        raise ValueError(f"run config lacks {missing}; it has the other stage 5 net keys")
    else:
        net_config = config

    # A size that does not match the saved weights makes load_state_dict raise, so a wrong size
    # fails loudly. A wrong window would not (the LSTM reads any number of rows), which is why
    # the window is returned from the same config instead of left to a default.
    # The head is read from the run's own config: only a classifier run has the key, so any
    # other run, older ones included, is an mse net. A wrong head also fails loudly, since the
    # last layer's size (1 or 3 outputs) would not match the saved weights.
    net = QNet(
        width=net_config["width"],
        hidden_layers=net_config["hidden_layers"],
        history_hidden=net_config["history_hidden"],
        head=config.get("head", HEAD_MSE),
    )
    # map_location: a checkpoint is saved from the CPU copy, but loading must not depend on it.
    # weights_only: the file holds tensors only, so torch refuses to run any code stored in it.
    net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    # Eval mode turns off anything that behaves differently in training (dropout, batch
    # statistics). QNet has none today; this keeps evaluation right if one is added.
    net.eval()
    return net, net_config["history_window"]


def checkpoint_agent(net, history_window, observation, actions, rng):
    """
    Plays the action the net scores highest (equation 15).
    net, history_window: as load_checkpoint_net returns them. The caller binds both with
    functools.partial, since play_out calls an agent as agent(observation, actions, rng).
    observation, actions, rng: as play_out passes them. Returns one of actions.
    A forced turn (one legal action) returns it without calling the net; equal scores go to the
    lowest index; no gradients are recorded. All three are choose_action's own behaviour.
    """
    decision = encode_decision(observation, actions, history_window)
    # With epsilon 0 choose_action still draws one number from rng on a turn with a choice, and
    # then never takes the random branch. The draw is the same on every replay of a deal.
    index = choose_action(net, decision, EVAL_EPSILON, rng)
    return actions[index]


def listed_net_checkpoints(table_name):
    """
    The nets a mixed table names itself (its (run name, checkpoint) seats), in seat order.
    table_name: a key of MIXED_TABLES.
    Returns a list of (checkpoint path, run config) pairs, the form load_checkpoint_net takes;
    empty for a table that names no net. Each net keeps its own run's config, since the listed
    nets differ in width. Raises SystemExit when a listed checkpoint or config is missing.
    """
    listed = []
    for seat in MIXED_TABLES[table_name]:
        # A bot name or MIXED_TABLE_NET is a string; only a listed net is a pair.
        if isinstance(seat, str):
            continue
        run_name, updates = seat
        # The listed nets are M3 runs, so they are found under M3's slug whatever --slug says.
        run_dir = RUNS_DIR / run_name
        checkpoint_path = run_dir / f"checkpoint_{updates:06d}.pt"
        config_path = run_dir / "config.json"
        if not checkpoint_path.exists() or not config_path.exists():
            raise SystemExit(f"mixed table {table_name!r} needs {checkpoint_path} and its config")
        with open(config_path) as file:
            listed.append((str(checkpoint_path), json.load(file)))
    return listed


def mixed_table_field(table_name, field_net_agent, listed_net_agents):
    """
    The field agents of one mixed table, in seat order: the input mixed_table_differences takes.
    table_name: a key of MIXED_TABLES. field_net_agent: the --field-run net as an agent, or None
      for a table with no MIXED_TABLE_NET seat. listed_net_agents: one agent per listed-net seat
      (listed_net_checkpoints, loaded), in seat order; empty for a table that lists none.
    Returns a list of 3 agents. Raises ValueError when the agents given do not fit the seats:
    a net table with no net, a net given to a table that would never seat it, or a number of
    listed agents other than the table's listed-net seats.
    """
    seats = MIXED_TABLES[table_name]
    if (MIXED_TABLE_NET in seats) != (field_net_agent is not None):
        raise ValueError(f"mixed table {table_name!r} and the field net do not match")
    listed_seat_count = 0
    for seat in seats:
        if not isinstance(seat, str):
            listed_seat_count += 1
    if listed_seat_count != len(listed_net_agents):
        raise ValueError(
            f"mixed table {table_name!r} lists {listed_seat_count} nets, "
            f"got {len(listed_net_agents)} agents"
        )

    # Listed nets fill their seats in the order the table names them.
    field_agents = []
    next_listed = 0
    for seat in seats:
        if seat == MIXED_TABLE_NET:
            field_agents.append(field_net_agent)
        elif isinstance(seat, str):
            field_agents.append(AGENTS[seat])
        else:
            field_agents.append(listed_net_agents[next_listed])
            next_listed += 1
    return field_agents


def evaluate_checkpoint(task):
    """
    Scores one checkpoint against one field agent on dev deals. Runs in a worker process.
    task: (checkpoint_path, field_name, num_players, num_deals, seed, run_config,
    field_checkpoint), one tuple because a process pool hands a worker one argument. seed is
    ≥ 10; run_config is the run's config.json, which names the net's sizes and window.
    field_checkpoint: None, and field_name is a key of AGENTS; or (path, config) of a second
    checkpoint that plays every field seat (net against net), and field_name is its label.
    field_name MIXED_PREFIX + a MIXED_TABLES key: that mixed table instead
    (mixed_table_field, mixed_table_differences); field_checkpoint is its net seat or None, and
    the nets the table lists itself are loaded here (listed_net_checkpoints).
    Each net is built from its own run's config, so the nets may differ in size and window.
    Returns a dict: checkpoint (file name), field, mean, ci_low, ci_high (95% bootstrap CI of
    the mean), standard_deviation, seconds (play time), differences (list of num_deals floats,
    the per-deal paired differences in deal order). Positive means the checkpoint is stronger.

    Every checkpoint sees the same games: the deals come from seed alone, and each rotation's
    rng is named by seed, deal and rotation, never by the checkpoint. So two checkpoints'
    differences can be compared deal by deal.
    """
    checkpoint_path, field_name, num_players, num_deals, seed, run_config, field_checkpoint = task

    # Many workers run at once, one per core. Torch's default would give each of them a thread
    # per core, all waiting on each other.
    torch.set_num_threads(1)

    net, history_window = load_checkpoint_net(checkpoint_path, run_config)
    test_agent = functools.partial(checkpoint_agent, net, history_window)
    field_agent = None
    if field_checkpoint is not None:
        field_path, field_config = field_checkpoint
        field_net, field_window = load_checkpoint_net(field_path, field_config)
        field_agent = functools.partial(checkpoint_agent, field_net, field_window)

    # A mixed table seats a list of field agents; any other field is one agent in every seat.
    field_agents = None
    if field_name.startswith(MIXED_PREFIX):
        table_name = field_name[len(MIXED_PREFIX):]
        listed_agents = []
        for listed_path, listed_config in listed_net_checkpoints(table_name):
            listed_net, listed_window = load_checkpoint_net(listed_path, listed_config)
            listed_agents.append(functools.partial(checkpoint_agent, listed_net, listed_window))
        field_agents = mixed_table_field(table_name, field_agent, listed_agents)
    elif field_agent is None:
        field_agent = AGENTS[field_name]

    # False: dev deals. It is fixed here, so no argument can reach the sealed set, and
    # select_deals raises on a seed below 10.
    deck_orders = select_deals(num_players, num_deals, seed, False)

    start = time.perf_counter()
    if field_agents is None:
        differences = paired_differences(
            deck_orders, num_players, test_agent, field_agent, TEST_SEATS, seed
        )
    else:
        differences = mixed_table_differences(
            deck_orders, num_players, test_agent, field_agents, seed
        )
    seconds = time.perf_counter() - start

    # Same rng name as evaluate_agents.py, so the CI replays from the seed.
    mean, low, high = bootstrap_ci(differences, random.Random(f"{seed}:bootstrap"))

    # A standard deviation needs two values.
    standard_deviation = None
    if len(differences) > 1:
        standard_deviation = statistics.stdev(differences)

    return {
        "checkpoint": Path(checkpoint_path).name,
        "field": field_name,
        "mean": mean,
        "ci_low": low,
        "ci_high": high,
        "standard_deviation": standard_deviation,
        "seconds": round(seconds, 2),
        "differences": differences,
    }


def main():
    """Parses the command line, scores the run's checkpoints, and writes the three files."""
    parser = argparse.ArgumentParser(description="Score a run's checkpoints on dev deals.")
    parser.add_argument("--run", required=True, help="run name under runs/<slug>/")
    # The same slug places the run (runs/<slug>/), any --field-run, and the results.
    parser.add_argument(
        "--slug",
        choices=RUN_SLUGS,
        default=DEFAULT_SLUG,
        help=f"manifest slug of the run, runs/<slug>/ (default {DEFAULT_SLUG})",
    )
    parser.add_argument("--fields", help="field agents, comma-separated; default random,greedy")
    # Net against net: a second run's checkpoint plays every field seat. Both flags or neither.
    parser.add_argument("--field-run", help="run whose checkpoint is the field")
    parser.add_argument("--field-checkpoint", type=int, help="that checkpoint's updates done")
    # A mixed table (MIXED_TABLES): one agent per field seat; "styles" needs --field-run's net.
    parser.add_argument("--mixed-table", choices=sorted(MIXED_TABLES), help="mixed table (stage 5)")
    parser.add_argument("--deals", type=int, default=1000, help="deals per (checkpoint, field)")
    parser.add_argument("--seed", type=int, default=22, help=f"dev seed, ≥ {DEV_SEED_MIN}")
    parser.add_argument("--checkpoints", help="updates-done numbers, e.g. 0,3125; default all")
    parser.add_argument("--workers", type=int, help="processes; default the usable cores")
    args = parser.parse_args()

    # select_deals refuses the seed too, but inside a worker, after the pool has started.
    if args.seed < DEV_SEED_MIN:
        raise SystemExit(f"dev seeds are ≥ {DEV_SEED_MIN}; 0–2 are test seeds, got {args.seed}")

    # A net field is its own evaluation: mixing it with field agents would put two kinds of
    # result in one file.
    if (args.field_run is None) != (args.field_checkpoint is None):
        raise SystemExit("--field-run and --field-checkpoint go together")
    # Checked here as well as in the worker, so a wrong command stops before the pool starts.
    if args.mixed_table is not None:
        table_has_net = MIXED_TABLE_NET in MIXED_TABLES[args.mixed_table]
        if table_has_net != (args.field_run is not None):
            raise SystemExit(f"--mixed-table {args.mixed_table} needs --field-run if and only if "
                             "it has a net seat")
        if args.fields is not None:
            raise SystemExit("--fields and --mixed-table are separate evaluations; give one")
        # A run seated at its own table would play copies of itself, which the other runs scored
        # on that table do not: its score would not compare (review 2026-11-30).
        for seat in MIXED_TABLES[args.mixed_table]:
            if not isinstance(seat, str) and seat[0] == args.run:
                raise SystemExit(f"--mixed-table {args.mixed_table} seats {args.run} itself; "
                                 "score a run that is not one of the table's nets")
        # A missing listed net stops the run here, before the workers start.
        listed_net_checkpoints(args.mixed_table)
    field_checkpoint = None
    if args.field_run is not None:
        if args.fields is not None:
            raise SystemExit("--fields and --field-run are separate evaluations; give one")
        field_dir = slug_runs_dir(args.slug) / args.field_run
        field_path = field_dir / f"checkpoint_{args.field_checkpoint:06d}.pt"
        if not field_path.exists():
            raise SystemExit(f"{field_path} not found")
        with open(field_dir / "config.json") as file:
            field_config = json.load(file)
        field_checkpoint = (str(field_path), field_config)
        if args.mixed_table is not None:
            field_names = [MIXED_PREFIX + args.mixed_table]
        else:
            field_names = ["net"]
    elif args.mixed_table is not None:
        field_names = [MIXED_PREFIX + args.mixed_table]
    elif args.fields is None:
        field_names = ["random", "greedy"]
    else:
        field_names = args.fields.split(",")
        for field_name in field_names:
            if field_name not in AGENTS:
                raise SystemExit(f"unknown field {field_name!r}; choose from {sorted(AGENTS)}")

    run_dir = slug_runs_dir(args.slug) / args.run
    config_path = run_dir / "config.json"
    if not config_path.exists():
        raise SystemExit(f"{config_path} not found: not a training run's directory")
    with open(config_path) as file:
        run_config = json.load(file)

    # checkpoint_<updates done>.pt, zero-padded, so sorting the names sorts by updates done.
    updates_by_path = {}
    for path in sorted(run_dir.glob("checkpoint_*.pt")):
        updates_by_path[path] = int(path.stem.split("_")[1])

    if args.checkpoints is not None:
        wanted = set()
        for part in args.checkpoints.split(","):
            wanted.add(int(part))
        missing = wanted - set(updates_by_path.values())
        if missing:
            raise SystemExit(f"{run_dir} has no checkpoint at updates {sorted(missing)}")
        chosen = {}
        for path, updates in updates_by_path.items():
            if updates in wanted:
                chosen[path] = updates
        updates_by_path = chosen
    if len(updates_by_path) == 0:
        raise SystemExit(f"{run_dir} holds no checkpoint_*.pt")

    # One task per (checkpoint, field), checkpoints in training order.
    tasks = []
    for path in updates_by_path:
        for field_name in field_names:
            tasks.append(
                (
                    str(path),
                    field_name,
                    run_config["players"],
                    args.deals,
                    args.seed,
                    run_config,
                    field_checkpoint,
                )
            )

    # sched_getaffinity (Linux only) counts the cores this process may use, which on a shared
    # machine can be fewer than the machine has.
    workers = args.workers
    if workers is None:
        if hasattr(os, "sched_getaffinity"):
            workers = len(os.sched_getaffinity(0))
        else:
            workers = os.cpu_count()
    workers = min(workers, len(tasks))

    # "spawn", as in train: each worker is a fresh Python process, so none inherits torch's
    # threads. map returns the results in task order, whichever task finishes first.
    start = time.perf_counter()
    context = torch.multiprocessing.get_context("spawn")
    with context.Pool(workers) as pool:
        results = pool.map(evaluate_checkpoint, tasks)
    total_seconds = time.perf_counter() - start

    name = f"{args.run}_eval_dev_n{args.deals}_seed{args.seed}"
    # A net-against-net result gets its own name, so it cannot replace the curve against agents.
    # A mixed table's result names its table, so two tables never share a file.
    if args.mixed_table is not None:
        name += "_" + MIXED_PREFIX + args.mixed_table
    if field_checkpoint is not None:
        name += f"_vs_{args.field_run}_ckpt{args.field_checkpoint}"
    # A partial curve gets its own name, so it cannot replace the full one.
    if args.checkpoints is not None:
        chosen_numbers = []
        for updates in updates_by_path.values():
            chosen_numbers.append(str(updates))
        name += "_ckpt" + "-".join(chosen_numbers)
    out_dir = run_results_dir(RESULTS_ROOT / args.slug, args.run)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / (name + ".csv"), "w", newline="") as curve_file:
        with open(out_dir / (name + "_deals.csv"), "w", newline="") as deals_file:
            curve = csv.writer(curve_file)
            deals = csv.writer(deals_file)
            curve.writerow(
                ["checkpoint", "samples", "field", "mean", "ci_low", "ci_high",
                 "standard_deviation", "seconds"]
            )
            deals.writerow(["checkpoint", "field", "deal_index", "difference"])
            for task, result in zip(tasks, results):
                updates = updates_by_path[Path(task[0])]
                # Training samples the checkpoint has seen: the curve's x-axis.
                samples = updates * run_config["samples_per_update"]
                curve.writerow(
                    [updates, samples, result["field"], result["mean"], result["ci_low"],
                     result["ci_high"], result["standard_deviation"], result["seconds"]]
                )
                for deal_index, difference in enumerate(result["differences"]):
                    deals.writerow([updates, result["field"], deal_index, difference])
                print(
                    f"{samples:>12,} samples vs {result['field']}: mean {result['mean']:+.4f}, "
                    f"95% CI [{result['ci_low']:+.4f}, {result['ci_high']:+.4f}]"
                )

    commit, uncommitted_changes = git_state()
    summary = {
        "run": args.run,
        "fields": field_names,
        "deals": args.deals,
        "seed": args.seed,
        "source": "dev",
        "test_seats": list(TEST_SEATS),
        "checkpoints": list(updates_by_path.values()),
        "workers": workers,
        "total_seconds": round(total_seconds, 2),
        "git_commit": commit,
        "uncommitted_changes": uncommitted_changes,
        # The commit the training run recorded: the code that made the checkpoints.
        "run_git_commit": run_config["git_commit"],
        "run_uncommitted_changes": run_config["uncommitted_changes"],
    }
    if field_checkpoint is not None:
        summary["field_run"] = args.field_run
        summary["field_checkpoint"] = args.field_checkpoint
        summary["field_run_git_commit"] = field_checkpoint[1]["git_commit"]
    with open(out_dir / (name + ".json"), "w") as file:
        json.dump(summary, file, indent=2)
    print(f"{name}: {len(tasks)} evaluations in {total_seconds:.1f} s on {workers} workers")


if __name__ == "__main__":
    main()
