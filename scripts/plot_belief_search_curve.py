"""
The belief-search curve on the dev net: search vs the raw net at every k, and what each k costs
(stage plan belief_search, stage 2 outcome).

Mechanism. Every k is scored on the same dev deals 0-299 (seed 22), the deals all four k share,
so the points differ only by k. A point is the mean per-deal paired difference (search minus the
raw net, from belief_search_eval.py's _deals.csv) with its percentile-bootstrap 95% CI
(evaluate.bootstrap_ci). Above 0 means search beats the net. The cost panel is the rollout
decisions per searched turn, from each eval's summary CSV: a count of net decisions, so it does
not depend on how busy teapot was.

Run from the repo root:
    PYTHONPATH=src .venv/bin/python scripts/plot_belief_search_curve.py
Writes belief_search_curve.png to the dev run's results folder.
"""

import csv
import random
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from stacker.evaluate import bootstrap_ci  # noqa: E402

RUN = "4p1d_dmc_teapot_a24_u93750_seed20_width1024-adam-lr3e-4"
RESULTS_DIR = Path("results/belief_search/runs") / RUN
PREFIX = RUN + "_ckpt93750_search_"
# Each eval's file stem, by the k it holds; k=1 and k=4 share one eval.
EVAL_STEMS = {
    1: "k1-4_eval_dev_n1000_seed22",
    4: "k1-4_eval_dev_n1000_seed22",
    16: "k16_eval_dev_n300_seed22",
    64: "k64_eval_dev_n300_seed22",
}
# Deals 0-299: the ones every k played.
SHARED_DEAL_COUNT = 300
FIGURE_SIZE = (10, 4)
LOG_BASE = 2
ERROR_BAR_CAP_SIZE = 4


def curve_point_on_shared_deals(samples_per_move):
    """
    Mean and 95% CI of search minus the raw net at one k, on deals 0-299.
    Returns (mean, ci_low, ci_high).
    """
    deals_path = RESULTS_DIR / (PREFIX + EVAL_STEMS[samples_per_move] + "_deals.csv")
    differences = []
    with open(deals_path) as file:
        for row in csv.DictReader(file):
            if int(row["samples_per_move"]) != samples_per_move:
                continue
            if int(row["deal_index"]) < SHARED_DEAL_COUNT:
                differences.append(float(row["difference"]))
    if len(differences) != SHARED_DEAL_COUNT:
        raise ValueError(f"k={samples_per_move}: {len(differences)} shared deals, not {SHARED_DEAL_COUNT}")
    return bootstrap_ci(differences, random.Random(f"curve:k{samples_per_move}"))


def rollout_decisions_per_turn(samples_per_move):
    """Rollout decisions per searched turn at one k, from its eval's summary CSV."""
    summary_path = RESULTS_DIR / (PREFIX + EVAL_STEMS[samples_per_move] + ".csv")
    with open(summary_path) as file:
        for row in csv.DictReader(file):
            if int(row["samples_per_move"]) == samples_per_move:
                return float(row["rollout_decisions_per_searched_turn"])
    raise ValueError(f"no summary row for k={samples_per_move}")


def main():
    sample_counts = sorted(EVAL_STEMS)
    means = []
    lower_errors = []
    upper_errors = []
    costs = []
    for samples_per_move in sample_counts:
        mean, ci_low, ci_high = curve_point_on_shared_deals(samples_per_move)
        means.append(mean)
        # errorbar takes the distance from the mean to each CI end.
        lower_errors.append(mean - ci_low)
        upper_errors.append(ci_high - mean)
        costs.append(rollout_decisions_per_turn(samples_per_move))
        print(f"k={samples_per_move}: mean {mean:+.4f}, 95% CI [{ci_low:+.4f}, {ci_high:+.4f}]")

    figure, (score_axis, cost_axis) = plt.subplots(nrows=1, ncols=2, figsize=FIGURE_SIZE)

    score_axis.errorbar(sample_counts, means, yerr=[lower_errors, upper_errors], marker="o", capsize=ERROR_BAR_CAP_SIZE)
    score_axis.axhline(0, color="gray", linestyle="--", linewidth=1)
    score_axis.set_xscale("log", base=LOG_BASE)
    score_axis.set_xticks(sample_counts, labels=sample_counts)
    score_axis.set_xlabel("k, guessed deals per legal move")
    score_axis.set_ylabel("search minus raw net, points per hand")
    score_axis.set_title("Search vs the dev net, deals 0-299, 95% CI")

    cost_axis.plot(sample_counts, costs, marker="o")
    cost_axis.set_xscale("log", base=LOG_BASE)
    cost_axis.set_yscale("log")
    cost_axis.set_xticks(sample_counts, labels=sample_counts)
    cost_axis.set_xlabel("k, guessed deals per legal move")
    cost_axis.set_ylabel("rollout decisions per searched turn")
    cost_axis.set_title("Cost per searched turn")

    figure.tight_layout()
    out_path = RESULTS_DIR / "belief_search_curve.png"
    figure.savefig(out_path)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
