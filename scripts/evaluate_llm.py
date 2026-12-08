"""
Paired duplicate-deal evaluation of an LLM playing 4p1d (stage plan llm_play, piece 5).

The LLM takes one seat and a field agent the other three (1v3), and every deal is played once per
seat rotation, exactly as scripts/evaluate_agents.py does for the rule bots. The field is any
rung of the ladder: random, greedy, heuristic, or the trained specialist net (--checkpoint).
Exploration only: dev deals from a seed ≥ 10, never the sealed set.

A model call is slow (about 7 s) but spends that time waiting, so deals run in a thread pool.
Each deal keeps its real deal_index, which names its agents' rng, so thread order never changes
a result. Every model reply goes to the run's replies.jsonl; rerunning the same command replays
those replies instead of asking again, so a crashed or extended run resumes where it stopped.
The run folder's name leaves out the deal count: dev deals are the same prefix for any count, so
a 10-deal probe's replies are reused when the same run is extended to N deals.

Run from the repo root, e.g. Sonnet vs the heuristic on 10 dev deals:
    PYTHONPATH=src .venv/bin/python scripts/evaluate_llm.py --field heuristic --deals 10 --seed 10
Qwen3-8B (--model qwen) needs its vLLM server up on the same machine (teapot); its calls are
GPU-bound, not waiting on a remote service, so more --workers batch more requests per GPU step.
Output: results/llm_play/runs/<run>/ with replies.jsonl, deals.csv (deal_index, difference) and
summary.json (arguments, mean, CI, standard deviation, fallback rate, timings, git state).
"""

import argparse
import csv
import functools
import json
import random
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evaluate_agents import AGENTS, RESULTS_ROOT, git_state, run_results_dir, select_deals

from stacker.dmc import checkpoint_agent, load_checkpoint_net
from stacker.evaluate import POINTS_PER_HAND, bootstrap_ci, rotation_scores
from stacker.llm_agent import HOME_RULES_PROMPT, claude_cli_complete, make_llm_agent, vllm_complete
from stacker.sealed import config_name

# The config and seat format: one LLM seat against three field seats (stage plan llm_play).
NUM_PLAYERS = 4
TEST_SEATS = (0,)

# Deals played at once. Each waits on its own model call, so 4 cut wall time about 4x; how hard
# 4 parallel calls draw on the usage window is measured in the stage 2 probe.
DEFAULT_WORKERS = 4

# Where results go, and the files in each run's folder.
SLUG = "llm_play"
LOG_NAME = "replies.jsonl"
DEALS_CSV_NAME = "deals.csv"
SUMMARY_NAME = "summary.json"

# The field rungs a run can name: the rule bots, plus the trained net loaded from --checkpoint.
SPECIALIST_FIELD = "specialist"

# The LLMs a run can test, by the name that goes into the run folder: Sonnet through the claude
# CLI, and Qwen3-8B through a vLLM server on the same machine (stage 3).
LLM_BACKENDS = {"claude": claude_cli_complete, "qwen": vllm_complete}
DEFAULT_LLM = "claude"


def deal_differences(deck_orders, test_agent, field_agent, seed, workers):
    """
    The paired per-deal difference for each deal, in deal order: the test agent's mean points
    per hand over the rotations, minus the field's share (0.75 for 1v3, see
    evaluate.paired_differences). Positive means the test agent is stronger.
    deck_orders: list of deals, each a list of Cards; a deal's position is its deal_index.
    test_agent, field_agent: agent(observation, actions, rng) -> one of actions.
    seed: names the agents' rng with deal_index. workers: deals played at once.
    Same numbers as evaluate.paired_differences, played in parallel.
    """
    field_share = len(TEST_SEATS) * POINTS_PER_HAND / NUM_PLAYERS

    # One deal's difference; deal_index is passed in, so a thread never decides which deal it is.
    def one_deal(deal_index):
        scores = rotation_scores(
            deck_orders[deal_index], NUM_PLAYERS, test_agent, field_agent, TEST_SEATS, seed, deal_index
        )
        return sum(scores) / NUM_PLAYERS - field_share

    # pool.map returns results in the order of its inputs, whatever order the threads finish in.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        differences = list(pool.map(one_deal, range(len(deck_orders))))
    return differences


def fallback_rate(log_path):
    """
    The share of model calls whose reply could not be used, so greedy's move was played.
    log_path: a run's replies.jsonl. Returns a float in [0, 1], or None when no call was made.
    Forced turns never call the model, so they are in neither count.
    """
    calls = 0
    fallbacks = 0
    with open(log_path, encoding="utf-8") as log_file:
        for line in log_file:
            record = json.loads(line)
            calls += 1
            if record["fallback"]:
                fallbacks += 1
    if calls == 0:
        return None
    else:
        return fallbacks / calls


def main():
    """Parses the command line, plays the deals, and writes the run's CSV and summary JSON."""
    parser = argparse.ArgumentParser(description="Paired evaluation of an LLM (1v3) against a field.")
    field_choices = sorted(AGENTS)
    field_choices.append(SPECIALIST_FIELD)
    parser.add_argument("--model", choices=sorted(LLM_BACKENDS), default=DEFAULT_LLM, help="the LLM under test")
    parser.add_argument("--field", choices=field_choices, required=True)
    parser.add_argument("--checkpoint", help="the specialist net's checkpoint_*.pt (field specialist only)")
    parser.add_argument("--deals", type=int, required=True, help="number of deals N")
    parser.add_argument("--seed", type=int, required=True, help="dev seed, ≥ 10")
    parser.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="deals played at once")
    args = parser.parse_args()

    # The field agent. The net's run config sits beside its checkpoint and sets its sizes.
    if args.field == SPECIALIST_FIELD:
        if args.checkpoint is None:
            raise SystemExit("--field specialist needs --checkpoint")
        checkpoint_path = Path(args.checkpoint)
        with open(checkpoint_path.parent / "config.json") as file:
            run_config = json.load(file)
        net, history_window = load_checkpoint_net(checkpoint_path, run_config)
        field_agent = functools.partial(checkpoint_agent, net, history_window)
        field_label = SPECIALIST_FIELD + "-" + checkpoint_path.parent.name + "-" + checkpoint_path.stem
    else:
        if args.checkpoint is not None:
            raise SystemExit("--checkpoint is only for --field specialist")
        field_agent = AGENTS[args.field]
        field_label = args.field

    # select_deals refuses a seed below 10, so test seeds never reach an exploration run. It runs
    # before the folder is made, so a refused run leaves nothing behind.
    deck_orders = select_deals(NUM_PLAYERS, args.deals, args.seed, False)

    # The run folder; no deal count in the name, so extending a run replays its earlier replies.
    run_name = f"{config_name(NUM_PLAYERS)}_{args.model}-vs-{field_label}_dev_seed{args.seed}"
    out_dir = run_results_dir(RESULTS_ROOT / SLUG, run_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / LOG_NAME

    llm_agent = make_llm_agent(LLM_BACKENDS[args.model], HOME_RULES_PROMPT, log_path)

    # The code state is read before play, not after: a run lasts hours, and a commit or edit made
    # meanwhile must not be recorded as the code that ran.
    commit, uncommitted_changes = git_state()

    start = time.perf_counter()
    differences = deal_differences(deck_orders, llm_agent, field_agent, args.seed, args.workers)
    play_seconds = time.perf_counter() - start

    mean, low, high = bootstrap_ci(differences, random.Random(f"{args.seed}:bootstrap"))

    # σ of the per-deal differences: the probe's input to the power analysis that sets N.
    if len(differences) > 1:
        standard_deviation = statistics.stdev(differences)
    else:
        standard_deviation = None

    # A log with no line yet (every turn forced) has no file; that run made no calls.
    if log_path.exists():
        rate = fallback_rate(log_path)
    else:
        rate = None

    with open(out_dir / DEALS_CSV_NAME, "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["deal_index", "difference"])
        for deal_index in range(len(differences)):
            writer.writerow([deal_index, differences[deal_index]])

    summary = {
        "players": NUM_PLAYERS,
        "test": args.model,
        "field": field_label,
        "checkpoint": args.checkpoint,
        "test_seats": list(TEST_SEATS),
        "deals": args.deals,
        "seed": args.seed,
        "source": "dev",
        "mean": mean,
        "ci_low": low,
        "ci_high": high,
        "standard_deviation": standard_deviation,
        "fallback_rate": rate,
        "bootstrap_resamples_seed": f"{args.seed}:bootstrap",
        "workers": args.workers,
        "git_commit": commit,
        "uncommitted_changes": uncommitted_changes,
        "play_seconds": round(play_seconds, 2),
    }
    with open(out_dir / SUMMARY_NAME, "w") as file:
        json.dump(summary, file, indent=2)

    print(
        f"{run_name}: mean {mean:+.4f}, 95% CI [{low:+.4f}, {high:+.4f}], sd {standard_deviation}, "
        f"fallback rate {rate}, play {play_seconds:.1f} s"
    )


if __name__ == "__main__":
    main()
