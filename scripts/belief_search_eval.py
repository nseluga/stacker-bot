"""
Belief search against the raw net it searches with, on dev deals (stage plan belief_search,
stage 1 piece 5).

Mechanism. search_agent holds one seat and the raw net (checkpoint_agent, the same weights) holds
the other three; every deal is played once per rotation, so search sits in each seat once. The
paired difference of a deal is search's mean points over its rotations minus what the raw net
would have scored in those seats. That second number needs no second table: with the raw net in
every seat, the seats search held cover every seat once, so they average exactly
POINTS_PER_HAND / players (0.75 at 4 players), as in evaluate.paired_differences. Positive means
search beats the raw net. The 95% CI is the percentile bootstrap over deals (evaluate.bootstrap_ci).

Exploration only (rule 2): dev seeds ≥ 10, and there is no path to the sealed deals here.

Deals are split into chunks, one worker process per chunk. Each deal keeps its own deal_index, so
its rotation rngs are named exactly as in a one-process run: the numbers do not depend on the
number of workers.

Run from the repo root, e.g. 1x and 4x on the dev net, on teapot:
    PYTHONPATH=src .venv/bin/python scripts/belief_search_eval.py --run <run-name> \
        --checkpoint 93750 --samples 1,4 --device cuda
Reads runs/<run-slug>/<run-name>/ (config.json and checkpoint_<updates>.pt). Writes, under
results/belief_search/runs/<run-name>/, four files named
<run-name>_ckpt<updates>_search_k<k list>_eval_dev_n<deals>_seed<seed>:
    .csv         one row per k: mean, ci_low, ci_high, standard_deviation, searched turns,
                 rollout decisions per searched turn, worker seconds
    _deals.csv   one row per (k, deal): the paired difference, so two k compare deal by deal
    _qrank.csv   one row per searched turn: k, the net's rank of the move search played (1 = the
                 net's own top move), legal moves, rollout decisions
    .json        the arguments, git state now, and the training run's own commit
"""

import argparse
import csv
import functools
import json
import os
import random
import statistics
import time

import torch
from evaluate_agents import DEV_SEED_MIN, RESULTS_ROOT, git_state, run_results_dir, select_deals
from train_dmc import RUN_SLUGS, slug_runs_dir

from stacker.dmc import checkpoint_agent, load_checkpoint_net
from stacker.evaluate import POINTS_PER_HAND, bootstrap_ci, rotation_scores
from stacker.search import search_agent

# Search holds seat 0 at rotation 0 and the raw net every other seat (1v3 at four players).
SEARCH_SEATS = (0,)
# Results slug (manifest slug map); runs are read from --run-slug, the milestone that trained them.
RESULTS_SLUG = "belief_search"
DEFAULT_RUN_SLUG = "specialist"
# Deals per worker task: small enough that the workers finish close together.
DEALS_PER_CHUNK = 10
DEVICES = ("cpu", "cuda")
# Default workers on cuda: each worker opens its own CUDA context and copy of the net, so one per
# core could run the GPU out of memory. The teapot probe sets the real number with --workers.
CUDA_DEFAULT_WORKERS = 4


def assign_worker_to_next_gpu(worker_counter, gpu_count):
    """
    Runs once in each worker as it starts (the pool's initializer) and ties the worker to one GPU
    for its whole life: workers 0, 2, 4... get GPU 0 and 1, 3, 5... GPU 1 on a two-GPU machine.
    After set_device, torch.device("cuda") in the worker means that GPU, so the task code is
    unchanged. One GPU per worker keeps each worker's CUDA context and cached memory on one card.
    worker_counter: a multiprocessing Value shared by the workers, the next worker's number.
    gpu_count: GPUs to spread the workers over.
    """
    # The lock makes each worker's read-and-increment one step, so no two workers get one number.
    with worker_counter.get_lock():
        worker_number = worker_counter.value
        worker_counter.value += 1
    torch.cuda.set_device(worker_number % gpu_count)


def play_deal_chunk_with_search_seat(task):
    """
    Plays some dev deals with search in one seat and the raw net in the others, every rotation, and
    returns each deal's paired difference. Runs in a worker process.
    task: (checkpoint_path, run_config, samples_per_move, device_name, deal_indices, seed), one
      tuple because a process pool hands a worker one argument.
      run_config: the run's config.json, which names the net's sizes, window and player count.
      deal_indices: positions in select_deals order for seed; each deal keeps its own index, so
      its cards and rotation rngs are the same in any chunk.
    Returns a dict: samples_per_move; deal_indices; differences, one float per deal in that order;
      search_log, one (q_rank, legal moves, rollout decisions) per searched turn, in play order;
      seconds, play time.
    """
    checkpoint_path, run_config, samples_per_move, device_name, deal_indices, seed = task

    # Many workers run at once, one per core. Torch's default would give each a thread per core,
    # all waiting on each other.
    torch.set_num_threads(1)

    # Two copies of the same weights. The raw net acts through choose_action, which scores on the
    # CPU; search's copy goes to the chosen device, where its batched rollouts run.
    raw_net, history_window = load_checkpoint_net(checkpoint_path, run_config)
    search_net, _ = load_checkpoint_net(checkpoint_path, run_config)
    device = torch.device(device_name)
    search_net.to(device)

    search_log = []
    search_seat_agent = functools.partial(
        search_agent, search_net, history_window, samples_per_move, device, search_log
    )
    raw_net_agent = functools.partial(checkpoint_agent, raw_net, history_window)

    # False: dev deals; select_deals also raises on a seed below 10. The first n deals are the same
    # for any count, so asking for one past the highest index gives every deal its true cards.
    num_players = run_config["players"]
    deck_orders = select_deals(num_players, max(deal_indices) + 1, seed, False)

    # The raw net's points in search's seats, had it sat there too (module docstring).
    field_share = len(SEARCH_SEATS) * POINTS_PER_HAND / num_players

    start = time.perf_counter()
    differences = []
    for deal_index in deal_indices:
        scores = rotation_scores(
            deck_orders[deal_index],
            num_players,
            search_seat_agent,
            raw_net_agent,
            SEARCH_SEATS,
            seed,
            deal_index,
        )
        search_mean = sum(scores) / num_players
        differences.append(search_mean - field_share)
    seconds = time.perf_counter() - start

    return {
        "samples_per_move": samples_per_move,
        "deal_indices": list(deal_indices),
        "differences": differences,
        "search_log": search_log,
        "seconds": round(seconds, 2),
    }


def main():
    """
    Parses the command line, plays every (k, chunk) task on a process pool, and writes the four
    result files the module docstring lists, one row per k in .csv.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], allow_abbrev=False)
    parser.add_argument("--run", required=True, help="run name under runs/<run-slug>/")
    parser.add_argument("--run-slug", choices=RUN_SLUGS, default=DEFAULT_RUN_SLUG,
                        help=f"milestone the run trained under (default {DEFAULT_RUN_SLUG})")
    parser.add_argument("--checkpoint", type=int, required=True, help="the checkpoint's updates done")
    parser.add_argument("--samples", default="1,4", help="k list, guessed deals per move; default 1,4")
    parser.add_argument("--deals", type=int, default=1000, help="dev deals per k")
    parser.add_argument("--seed", type=int, default=22, help=f"dev seed, ≥ {DEV_SEED_MIN}")
    parser.add_argument("--workers", type=int, help=f"processes; default the usable cores, {CUDA_DEFAULT_WORKERS} on cuda")
    parser.add_argument("--device", choices=DEVICES, default="cpu", help="where search's net runs")
    args = parser.parse_args()

    # select_deals refuses a test seed too, but inside a worker, after the pool has started.
    if args.seed < DEV_SEED_MIN:
        raise SystemExit(f"dev seeds are ≥ {DEV_SEED_MIN}; 0–2 are test seeds, got {args.seed}")

    samples_list = []
    for part in args.samples.split(","):
        samples_list.append(int(part))
    # A repeated k would merge two runs' chunks into one row and count every deal twice.
    if len(set(samples_list)) != len(samples_list):
        raise SystemExit(f"--samples repeats a k: {args.samples}")

    run_dir = slug_runs_dir(args.run_slug) / args.run
    checkpoint_path = run_dir / f"checkpoint_{args.checkpoint:06d}.pt"
    if not checkpoint_path.exists():
        raise SystemExit(f"{checkpoint_path} not found")
    with open(run_dir / "config.json") as file:
        run_config = json.load(file)

    # One task per (k, chunk of DEALS_PER_CHUNK deals), k in the order given, deals in order.
    tasks = []
    for samples_per_move in samples_list:
        for first_deal in range(0, args.deals, DEALS_PER_CHUNK):
            last_deal = min(first_deal + DEALS_PER_CHUNK, args.deals)
            deal_indices = list(range(first_deal, last_deal))
            tasks.append(
                (str(checkpoint_path), run_config, samples_per_move, args.device, deal_indices,
                 args.seed)
            )

    # sched_getaffinity (Linux only) counts the cores this process may use, which on a shared
    # machine can be fewer than the machine has.
    workers = args.workers
    if workers is None and args.device == "cuda":
        workers = CUDA_DEFAULT_WORKERS
    if workers is None:
        if hasattr(os, "sched_getaffinity"):
            workers = len(os.sched_getaffinity(0))
        else:
            workers = os.cpu_count()
    workers = min(workers, len(tasks))

    # The code state at launch, which is the code the workers run: a commit made during a long
    # run must not be recorded, and a git failure must stop the run before it starts, not after.
    commit, uncommitted_changes = git_state()

    # "spawn": each worker is a fresh Python process, so none inherits torch's threads or a CUDA
    # context. map returns results in task order, whichever task finishes first.
    start = time.perf_counter()
    context = torch.multiprocessing.get_context("spawn")
    # On cuda every GPU gets an equal share of the workers; on cpu no worker touches a GPU.
    if args.device == "cuda":
        gpu_count = torch.cuda.device_count()
        worker_counter = context.Value("i", 0)
        pool = context.Pool(workers, assign_worker_to_next_gpu, (worker_counter, gpu_count))
    else:
        gpu_count = 0
        pool = context.Pool(workers)
    with pool:
        results = pool.map(play_deal_chunk_with_search_seat, tasks)
    total_seconds = time.perf_counter() - start

    k_label = "-".join(args.samples.split(","))
    name = (f"{args.run}_ckpt{args.checkpoint}_search_k{k_label}"
            f"_eval_dev_n{args.deals}_seed{args.seed}")
    out_dir = run_results_dir(RESULTS_ROOT / RESULTS_SLUG, args.run)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(out_dir / (name + ".csv"), "w", newline="") as summary_file, \
            open(out_dir / (name + "_deals.csv"), "w", newline="") as deals_file, \
            open(out_dir / (name + "_qrank.csv"), "w", newline="") as qrank_file:
        summary_rows = csv.writer(summary_file)
        deal_rows = csv.writer(deals_file)
        qrank_rows = csv.writer(qrank_file)
        summary_rows.writerow(
            ["samples_per_move", "mean", "ci_low", "ci_high", "standard_deviation",
             "searched_turns", "rollout_decisions_per_searched_turn", "worker_seconds"]
        )
        deal_rows.writerow(["samples_per_move", "deal_index", "difference"])
        qrank_rows.writerow(["samples_per_move", "q_rank", "legal_moves", "rollout_decisions"])

        for samples_per_move in samples_list:
            # This k's chunks, merged in deal order (tasks were made in deal order).
            differences = []
            search_log = []
            worker_seconds = 0
            for result in results:
                if result["samples_per_move"] != samples_per_move:
                    continue
                for position in range(len(result["deal_indices"])):
                    deal_index = result["deal_indices"][position]
                    difference = result["differences"][position]
                    differences.append(difference)
                    deal_rows.writerow([samples_per_move, deal_index, difference])
                for row in result["search_log"]:
                    search_log.append(row)
                    qrank_rows.writerow([samples_per_move, row[0], row[1], row[2]])
                worker_seconds += result["seconds"]

            # Same rng name as the other eval scripts, so the CI replays from the seed.
            mean, low, high = bootstrap_ci(differences, random.Random(f"{args.seed}:bootstrap"))
            # A standard deviation needs two values.
            standard_deviation = None
            if len(differences) > 1:
                standard_deviation = statistics.stdev(differences)
            # The cost of search per turn it searched: the rollouts' decisions (forced ones too).
            rollout_decisions = 0
            for row in search_log:
                rollout_decisions += row[2]
            decisions_per_turn = None
            if len(search_log) > 0:
                decisions_per_turn = rollout_decisions / len(search_log)

            summary_rows.writerow(
                [samples_per_move, mean, low, high, standard_deviation, len(search_log),
                 decisions_per_turn, round(worker_seconds, 2)]
            )
            print(f"k={samples_per_move}: mean {mean:+.4f}, 95% CI [{low:+.4f}, {high:+.4f}], "
                  f"{worker_seconds:.1f} worker-seconds for {len(differences)} deals")

    summary = {
        "run": args.run,
        "run_slug": args.run_slug,
        "checkpoint": args.checkpoint,
        "samples_per_move": samples_list,
        "deals": args.deals,
        "seed": args.seed,
        "source": "dev",
        "search_seats": list(SEARCH_SEATS),
        "device": args.device,
        "gpus": gpu_count,
        "workers": workers,
        "total_seconds": round(total_seconds, 2),
        "git_commit": commit,
        "uncommitted_changes": uncommitted_changes,
        # The commit the training run recorded: the code that made the checkpoint.
        "run_git_commit": run_config["git_commit"],
        "run_uncommitted_changes": run_config["uncommitted_changes"],
    }
    with open(out_dir / (name + ".json"), "w") as file:
        json.dump(summary, file, indent=2)
    print(f"{name}: {len(tasks)} tasks in {total_seconds:.1f} s on {workers} workers")


if __name__ == "__main__":
    main()
