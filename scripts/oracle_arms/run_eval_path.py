"""
Runs the eval-path check (stage plan `specialist_levers`, stage 2c, piece 7; decision log
2026-12-11) and writes its error table.

Each dev deal is played with the base net in every seat (oracle_arms.eval_path.q_error_rows).
Each predictor's error is the mean squared gap between its Q for the played move and the seat's
real final points, over all decisions. The CI resamples whole deals, since one deal's decisions
share its cards. The paired gaps (oracle true minus base, oracle true minus oracle fake) are taken
on the same resampled deals, so deal noise cancels in them.

Reading: oracle true below both base and oracle fake means the block reaches the net at eval.
Oracle true equal to oracle fake means it does not, so the oracle path is broken.

Dev deals only; select_deals refuses the test seeds.
Run: PYTHONPATH=src:scripts .venv/bin/python scripts/oracle_arms/run_eval_path.py --deals 200 --workers 4 --player base
Run once per --player (base, oracle): each net's Q is fairly judged only on its own games.
Output: results/specialist_explore/oracle_eval_path/summary_<player>_plays.json and
errors_<player>_plays.csv.
"""

import argparse
import csv
import json
import multiprocessing
import sys
import time
from pathlib import Path

import numpy as np
import torch

# The script lives in scripts/oracle_arms/; its siblings in scripts/ are imported by name.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_agents import git_state, select_deals
from oracle_arms.eval_path import q_error_rows

from stacker.dmc import load_checkpoint_net
from stacker.oracle import oracle_ranks_of
from stacker.style_profiles import CI_HIGH_PERCENT, CI_LOW_PERCENT, draw_deals

REPO_ROOT = Path(__file__).resolve().parents[2]
RUNS_DIR = REPO_ROOT / "runs" / "specialist_explore"
OUTPUT_DIR = REPO_ROOT / "results" / "specialist_explore" / "oracle_eval_path"
BASE_RUN = "4p1d_dmc_teapot_a24_u37500_seed20_adam-lr3e-4"
ORACLE_RUN = "4p1d_dmc_teapot_a24_u37500_seed20_oracle-all"
# The last end checkpoint of both runs, the one the verdict eval scored.
CHECKPOINT = "checkpoint_037500.pt"
FOUR_PLAYERS = 4
DEV_DEAL_SEED = 22
DEFAULT_DEALS = 200
BOOTSTRAP_SEED = 22
THREADS_PER_WORKER = 1

BASE = "base"
ORACLE_TRUE = "oracle_true"
ORACLE_FAKE = "oracle_fake"
# Which net plays every seat (--player); each output file is named for it.
ORACLE = "oracle"
PLAYERS = (BASE, ORACLE)
# Row field holding each predictor's Q.
Q_FIELD = {BASE: "q_base", ORACLE_TRUE: "q_oracle_true", ORACLE_FAKE: "q_oracle_fake"}
# Paired gaps reported: (name, predictor, minus predictor). Negative = the first predicts better.
GAPS = (
    ("true_minus_base", ORACLE_TRUE, BASE),
    ("true_minus_fake", ORACLE_TRUE, ORACLE_FAKE),
)

# Each worker loads both nets once and keeps them here.
worker_nets = {}


def load_run(run_name):
    """(net, history_window) and the config of one run's CHECKPOINT."""
    run_dir = RUNS_DIR / run_name
    config = json.loads((run_dir / "config.json").read_text())
    return load_checkpoint_net(run_dir / CHECKPOINT, config), config


def load_worker_nets():
    """Pool initializer: one torch thread, both nets loaded once per worker."""
    torch.set_num_threads(THREADS_PER_WORKER)
    worker_nets[BASE], unused_config = load_run(BASE_RUN)
    worker_nets[ORACLE_TRUE], oracle_config = load_run(ORACLE_RUN)
    worker_nets["ranks"] = oracle_ranks_of(oracle_config)


def deal_job(job):
    """Rows of one deal; job is (deck_order, deal_index, seed, oracle_plays)."""
    deck_order, deal_index, seed, oracle_plays = job
    return q_error_rows(
        deck_order, deal_index, FOUR_PLAYERS,
        worker_nets[BASE], worker_nets[ORACLE_TRUE], worker_nets["ranks"], seed, oracle_plays,
    )


def error_summary(rows):
    """
    Mean squared error of each predictor and the paired gaps, with 95% deal-bootstrap CIs.
    rows: q_error_rows dicts from any number of deals.
    Returns a dict: for each predictor, {mse, mse_low, mse_high}; for each GAPS name,
      {gap, gap_low, gap_high}; plus decisions and deals.
    How: squared errors are summed per deal; a resample picks deals with replacement and divides
    the picked sums by the picked decision counts, so each decision weighs the same.
    """
    deal_ids = []
    for row in rows:
        deal_ids.append(row["deal"])
    unique_deals, deal_of_row = np.unique(np.array(deal_ids), return_inverse=True)
    num_deals = len(unique_deals)
    decisions_per_deal = np.bincount(deal_of_row, minlength=num_deals)  # [deals]
    times_picked = draw_deals(num_deals, np.random.default_rng(BOOTSTRAP_SEED))  # [resamples, deals]
    picked_decisions = times_picked @ decisions_per_deal  # [resamples]

    summary = {"decisions": len(rows), "deals": num_deals}
    resampled_mse = {}
    for predictor in Q_FIELD:
        squared_errors = []
        for row in rows:
            squared_errors.append((row[Q_FIELD[predictor]] - row["final_points"]) ** 2)
        deal_sums = np.bincount(deal_of_row, weights=np.array(squared_errors), minlength=num_deals)
        resampled_mse[predictor] = (times_picked @ deal_sums) / picked_decisions  # [resamples]
        low, high = np.percentile(resampled_mse[predictor], [CI_LOW_PERCENT, CI_HIGH_PERCENT])
        summary[predictor] = {
            "mse": float(deal_sums.sum() / decisions_per_deal.sum()),
            "mse_low": float(low),
            "mse_high": float(high),
        }

    # Gaps per resample are differences on the same deals, so shared deal noise cancels.
    for gap_name, first, second in GAPS:
        gaps = resampled_mse[first] - resampled_mse[second]
        low, high = np.percentile(gaps, [CI_LOW_PERCENT, CI_HIGH_PERCENT])
        summary[gap_name] = {
            "gap": summary[first]["mse"] - summary[second]["mse"],
            "gap_low": float(low),
            "gap_high": float(high),
        }
    return summary


def main(argv=None):
    """Plays the dev deals in parallel, writes summary.json and errors.csv, prints the table."""
    parser = argparse.ArgumentParser(description="Oracle eval-path check, dev deals.")
    parser.add_argument("--deals", type=int, default=DEFAULT_DEALS)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--seed", type=int, default=DEV_DEAL_SEED, help="dev deal seed, ≥ 10")
    parser.add_argument("--player", choices=PLAYERS, default=BASE, help="the net in every seat")
    args = parser.parse_args(argv)

    deck_orders = select_deals(FOUR_PLAYERS, args.deals, args.seed, confirm=False)
    jobs = []
    for deal_index in range(len(deck_orders)):
        jobs.append((deck_orders[deal_index], deal_index, args.seed, args.player == ORACLE))

    start = time.perf_counter()
    rows = []
    with multiprocessing.Pool(args.workers, initializer=load_worker_nets) as pool:
        for deal_rows in pool.imap(deal_job, jobs):
            rows.extend(deal_rows)
    seconds = time.perf_counter() - start

    summary = error_summary(rows)
    commit, uncommitted_code = git_state(REPO_ROOT)
    summary.update({
        "player": args.player,
        "base_run": BASE_RUN, "oracle_run": ORACLE_RUN, "checkpoint": CHECKPOINT,
        "seed": args.seed, "seconds": seconds,
        "git_commit": commit, "uncommitted_code": uncommitted_code,
    })
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / f"summary_{args.player}_plays.json").write_text(json.dumps(summary, indent=2) + "\n")

    # One csv line per predictor and per gap, value and CI.
    with open(OUTPUT_DIR / f"errors_{args.player}_plays.csv", "w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["measure", "value", "low", "high"])
        for predictor in Q_FIELD:
            stats = summary[predictor]
            writer.writerow([predictor + "_mse", stats["mse"], stats["mse_low"], stats["mse_high"]])
        for gap_name, unused_first, unused_second in GAPS:
            stats = summary[gap_name]
            writer.writerow([gap_name, stats["gap"], stats["gap_low"], stats["gap_high"]])

    print(f"decisions: {summary['decisions']}, deals: {summary['deals']}, seconds: {seconds:.0f}")
    for predictor in Q_FIELD:
        stats = summary[predictor]
        print(f"{predictor} mse: {stats['mse']:.4f} [{stats['mse_low']:.4f}, {stats['mse_high']:.4f}]")
    for gap_name, unused_first, unused_second in GAPS:
        stats = summary[gap_name]
        print(f"{gap_name}: {stats['gap']:+.4f} [{stats['gap_low']:+.4f}, {stats['gap_high']:+.4f}]")


if __name__ == "__main__":
    main()
