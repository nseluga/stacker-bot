"""
Runs the cheating search check (stage plan `specialist_levers`, stage 2c, piece 8; decision log
2026-12-11) and writes its summary.

The cheating search (oracle_arms.cheating_search.CheatingSearchAgent) sits in one seat, the
specialist in the other three; evaluate.paired_differences rotates it through all 4 seats of each
dev deal. With the specialist as the only field, each deal's difference is the search's points per
hand minus what the specialist scores in the same seats. The CI resamples whole deals.

Reading rule, set before the run (2026-12-11): lower CI bound above READING_THRESHOLD points per
hand means knowing the hands is worth a lot to a planner (belief_search is the next lever); upper
bound below it means it is worth little even with planning (points to the generalist); a CI that
straddles it is inconclusive (1,000 deals next).

Dev deals only; select_deals refuses the test seeds.
Run: PYTHONPATH=src:scripts .venv/bin/python scripts/oracle_arms/run_cheating_search.py --deals 200 --workers 4
Output: results/specialist_explore/oracle_cheating_search/summary.json and per_deal.csv.
"""

import argparse
import csv
import json
import multiprocessing
import random
import sys
import time
from pathlib import Path

import torch

# The script lives in scripts/oracle_arms/; its siblings in scripts/ are imported by name.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_agents import git_state, select_deals
from oracle_arms.cheating_search import CheatingSearchAgent, DEFAULT_TOP_MOVES
from oracle_arms.run_eval_path import BASE_RUN, CHECKPOINT, load_run

from stacker.dmc import checkpoint_agent
from stacker.evaluate import POINTS_PER_HAND, bootstrap_ci, rotation_scores

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "results" / "specialist_explore" / "oracle_cheating_search"
FOUR_PLAYERS = 4
# 1v3: the search holds one seat, the specialist the other three.
TEST_SEATS = (0,)
DEV_DEAL_SEED = 22
DEFAULT_DEALS = 200
THREADS_PER_WORKER = 1
BOOTSTRAP_SEED = 22
# Points per hand: about 7% over the fair 0.75 share of one seat at 4 players.
READING_THRESHOLD = 0.05
LARGE = "large: knowing the hands is worth a lot to a planner"
SMALL = "small: knowing the hands is worth little even with planning"
INCONCLUSIVE = "inconclusive: CI straddles the threshold"


def cheating_summary(deal_records):
    """
    Mean gap with its 95% deal-bootstrap CI, the override rate and the reading.
    deal_records: one dict per deal with
      gap: search points per hand minus the specialist's, from paired_differences;
      searched_turns: the search seat's turns with at least two moves tried (forced turns excluded);
      overrides: those turns where it played a move other than the top-Q move.
    Returns a dict: deals, gap, gap_low, gap_high, searched_turns, overrides, override_rate,
      threshold, reading.
    The override rate pools turns over all deals, so each searched turn weighs the same.
    """
    gaps = []
    searched_turns = 0
    overrides = 0
    for record in deal_records:
        gaps.append(record["gap"])
        searched_turns += record["searched_turns"]
        overrides += record["overrides"]
    mean_gap, gap_low, gap_high = bootstrap_ci(gaps, random.Random(BOOTSTRAP_SEED))

    if gap_low > READING_THRESHOLD:
        reading = LARGE
    elif gap_high < READING_THRESHOLD:
        reading = SMALL
    else:
        reading = INCONCLUSIVE

    if searched_turns > 0:
        override_rate = overrides / searched_turns
    else:
        override_rate = 0.0

    return {
        "deals": len(gaps),
        "gap": mean_gap,
        "gap_low": gap_low,
        "gap_high": gap_high,
        "searched_turns": searched_turns,
        "overrides": overrides,
        "override_rate": override_rate,
        "threshold": READING_THRESHOLD,
        "reading": reading,
    }


# Each worker loads the specialist once and keeps it here.
worker_net = {}


def load_worker_net():
    """Pool initializer: one torch thread, the specialist (BASE_RUN at CHECKPOINT) loaded once."""
    torch.set_num_threads(THREADS_PER_WORKER)
    worker_net["net"], unused_config = load_run(BASE_RUN)


def deal_job(job):
    """
    One deal's record for cheating_summary. job: (deck_order, deal_index, seed).
    Plays the deal's 4 rotations (evaluate.rotation_scores) with a fresh search agent; the gap is
    its mean points per hand minus the specialist's own share of the same seats (the field share
    of evaluate.paired_differences, called per deal here so each deal keeps its own deal_index
    in the rng name).
    """
    deck_order, deal_index, seed = job
    net, history_window = worker_net["net"]
    search_agent = CheatingSearchAgent(net, history_window, DEFAULT_TOP_MOVES)

    def specialist(observation, actions, rng):
        return checkpoint_agent(net, history_window, observation, actions, rng)

    scores = rotation_scores(deck_order, FOUR_PLAYERS, search_agent, specialist, TEST_SEATS, seed, deal_index)
    field_share = len(TEST_SEATS) * POINTS_PER_HAND / FOUR_PLAYERS
    return {
        "deal": deal_index,
        "gap": sum(scores) / FOUR_PLAYERS - field_share,
        "searched_turns": search_agent.searched_turns,
        "overrides": search_agent.overrides,
    }


def main(argv=None):
    """Plays the dev deals in parallel, writes summary.json and per_deal.csv, prints the result."""
    parser = argparse.ArgumentParser(description="Cheating search vs the specialist, dev deals.")
    parser.add_argument("--deals", type=int, default=DEFAULT_DEALS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=DEV_DEAL_SEED, help="dev deal seed, ≥ 10")
    args = parser.parse_args(argv)

    deck_orders = select_deals(FOUR_PLAYERS, args.deals, args.seed, confirm=False)
    jobs = []
    for deal_index in range(len(deck_orders)):
        jobs.append((deck_orders[deal_index], deal_index, args.seed))

    start = time.perf_counter()
    deal_records = []
    with multiprocessing.Pool(args.workers, initializer=load_worker_net) as pool:
        for record in pool.imap(deal_job, jobs):
            deal_records.append(record)
    seconds = time.perf_counter() - start

    summary = cheating_summary(deal_records)
    commit, uncommitted_code = git_state(REPO_ROOT)
    summary.update({
        "specialist_run": BASE_RUN, "checkpoint": CHECKPOINT, "top_moves": DEFAULT_TOP_MOVES,
        "seed": args.seed, "seconds": seconds,
        "git_commit": commit, "uncommitted_code": uncommitted_code,
    })
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    with open(OUTPUT_DIR / "per_deal.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["deal", "gap", "searched_turns", "overrides"])
        for record in deal_records:
            writer.writerow([record["deal"], record["gap"], record["searched_turns"], record["overrides"]])

    print(f"deals: {summary['deals']}, seconds: {seconds:.0f}")
    print(f"gap: {summary['gap']:+.4f} [{summary['gap_low']:+.4f}, {summary['gap_high']:+.4f}] points per hand")
    print(f"override rate: {summary['override_rate']:.3f} ({summary['overrides']} of {summary['searched_turns']})")
    print(f"reading: {summary['reading']}")


if __name__ == "__main__":
    main()
