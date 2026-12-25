"""
How many test deals the ExIt arm needs (stage plan specialist_arms, step 2, "Reading").

The size is set before the arm is read, from nets that differ only by training luck: the three
plain 120M nets (seeds 20, 21, 23), already scored on the same 1,000 dev deals. For each pair of
nets, every deal gives one gap (first net's score minus the second's). The spread of those gaps
says how wide the interval around an average gap is at any number of deals.

A net's score on a deal is read two ways: from its last checkpoint alone, and averaged over its
last 3 checkpoints, the reading specialist_explore used. Averaging cancels part of the luck of
single hands, so the same deals give a narrower interval.

Limit: these three nets each started from scratch. The ExIt arm and its control share a start,
so they may differ less than these do.

Run from the repo root:
    PYTHONPATH=src .venv/bin/python scripts/exit_test_size.py
Output: results/specialist/checks/exit_test_size.json
"""

import json
import math
import statistics

from evaluate_agents import RESULTS_ROOT

from stacker.arms import end_scores
from stacker.characterize import POWER_MULTIPLIER

RUNS_DIR = RESULTS_ROOT / "specialist_explore" / "runs"
OUTPUT_PATH = RESULTS_ROOT / "specialist" / "checks" / "exit_test_size.json"

CONTROL_SEEDS = (20, 21, 23)
SEED_PAIRS = ((20, 21), (20, 23), (21, 23))
SAVED_DEALS = 1000

# Updates done at each checkpoint read: 37,500 updates is 120M rows.
READINGS = {
    "last checkpoint": (37500,),
    "last 3 checkpoints averaged": (35000, 36250, 37500),
}

# The four tables of the ExIt reading, each with the end of the file its scores are saved in.
STYLES_FIELD_NET = "4p1d_dmc_teapot_a24_u18750_seed20_ckpt18750"
TABLE_FILE_ENDINGS = {
    "heuristic": "deals.csv",
    "greedy": "deals.csv",
    "mixed-styles": f"mixed-styles_vs_{STYLES_FIELD_NET}_deals.csv",
    "mixed-nets": "mixed-nets_deals.csv",
}
FOUR_TABLES = "four-table average"

DEAL_COUNTS = (1000, 2000, 4000, 8000)

# A 95% interval reaches 1.96 standard errors to each side of the mean.
Z_95 = 1.96


def net_scores(seed, checkpoints):
    """
    One control net's score on every saved deal, at each table and averaged over the tables.
    seed: the net's training seed. checkpoints: the updates-done numbers to average.
    Returns {table: list of SAVED_DEALS floats}, position i = deal i, with one extra key,
      FOUR_TABLES, holding each deal's mean over the four tables.
    Raises ValueError if a file does not hold deals 0 to SAVED_DEALS - 1.
    """
    run_name = f"4p1d_dmc_teapot_a24_u37500_seed{seed}_width1024-adam-lr3e-4"
    scores = {}
    for table, file_ending in TABLE_FILE_ENDINGS.items():
        deals_csv = RUNS_DIR / run_name / f"{run_name}_eval_dev_n1000_seed22_{file_ending}"
        deal_indices, table_scores = end_scores(deals_csv, table, checkpoints)
        if deal_indices != list(range(SAVED_DEALS)):
            raise ValueError(f"{deals_csv}: does not hold deals 0 to {SAVED_DEALS - 1}")
        scores[table] = table_scores

    # Deal i is the same cards at all four tables, so its four scores are averaged first and the
    # deal stays the unit the interval is built on.
    averages = []
    for deal_index in range(SAVED_DEALS):
        total = 0.0
        for table in TABLE_FILE_ENDINGS:
            total += scores[table][deal_index]
        averages.append(total / len(TABLE_FILE_ENDINGS))
    scores[FOUR_TABLES] = averages
    return scores


def pair_gap(first_scores, second_scores):
    """
    The gap between two nets on the same deals.
    first_scores, second_scores: one float per deal, same deal order.
    Returns a dict: mean gap (first minus second), the gaps' standard deviation per deal, and the
      95% interval of the mean.
    """
    gaps = []
    for first_score, second_score in zip(first_scores, second_scores):
        gaps.append(first_score - second_score)
    mean = statistics.mean(gaps)
    deviation = statistics.stdev(gaps)
    half_width = Z_95 * deviation / math.sqrt(len(gaps))
    return {
        "mean": mean,
        "deviation_per_deal": deviation,
        "ci_low": mean - half_width,
        "ci_high": mean + half_width,
    }


def size_table(gap_by_pair):
    """
    What each number of deals buys, at the widest of the three pairs' spreads.
    gap_by_pair: {pair label: a pair_gap dict}, all for one table.
    Returns one dict per entry of DEAL_COUNTS: deals, ci_half_width, and smallest_gap_found (the
      true gap that a test of that size finds 80% of the time).
    """
    # The widest spread of the three pairs, so the size is not set by a lucky narrow pair.
    widest_deviation = 0.0
    for gap in gap_by_pair.values():
        widest_deviation = max(widest_deviation, gap["deviation_per_deal"])

    rows = []
    for deals in DEAL_COUNTS:
        # A true gap of POWER_MULTIPLIER standard errors is found 80% of the time (deals_needed).
        standard_error = widest_deviation / math.sqrt(deals)
        rows.append(
            {
                "deals": deals,
                "ci_half_width": Z_95 * standard_error,
                "smallest_gap_found": POWER_MULTIPLIER * standard_error,
            }
        )
    return rows


def main():
    """Compares the three control nets both ways, prints the gaps and sizes, writes the JSON."""
    record = {"control_seeds": CONTROL_SEEDS, "saved_deals": SAVED_DEALS, "readings": {}}
    for reading, checkpoints in READINGS.items():
        scores_by_seed = {}
        for seed in CONTROL_SEEDS:
            scores_by_seed[seed] = net_scores(seed, checkpoints)

        print(reading)
        tables = {}
        for table in (*TABLE_FILE_ENDINGS, FOUR_TABLES):
            gap_by_pair = {}
            for first_seed, second_seed in SEED_PAIRS:
                first_scores = scores_by_seed[first_seed][table]
                second_scores = scores_by_seed[second_seed][table]
                gap = pair_gap(first_scores, second_scores)
                gap_by_pair[f"seed {first_seed} minus seed {second_seed}"] = gap
                print(
                    f"  {table}, seed {first_seed} - {second_seed}: {gap['mean']:+.4f}"
                    f" [{gap['ci_low']:+.4f}, {gap['ci_high']:+.4f}]"
                )
            sizes = size_table(gap_by_pair)
            for row in sizes:
                print(
                    f"    {row['deals']} deals: ±{row['ci_half_width']:.4f},"
                    f" finds {row['smallest_gap_found']:.4f}"
                )
            tables[table] = {"gaps": gap_by_pair, "sizes": sizes}
        record["readings"][reading] = {"checkpoints": checkpoints, "tables": tables}

    with open(OUTPUT_PATH, "w") as file:
        json.dump(record, file, indent=2)
    print(f"wrote {OUTPUT_PATH}")


if __name__ == "__main__":
    main()
