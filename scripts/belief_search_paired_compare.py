"""
Paired comparison of two search budgets on the same dev deals (stage plan belief_search, stage 2
piece 3).

Mechanism. belief_search_eval.py writes one row per (k, deal): that deal's paired difference,
search's mean points minus the raw net's. Two k played on the same deal saw the same cards, so
subtracting their differences deal by deal cancels the luck of the deal and leaves only what the
extra samples changed. The mean of those per-deal gaps, with a percentile-bootstrap 95% CI over
deals (evaluate.bootstrap_ci), says whether the first k beats the second. Positive means the first
k scores higher. Deals are matched by deal_index, never by row order, and only deals both k played
count.

Run from the repo root, e.g. k=16 against k=4 on the stage 1 dev evals:
    PYTHONPATH=src .venv/bin/python scripts/belief_search_paired_compare.py \
        --deals-files <dir>/<..._k1-4_..._deals.csv> <dir>/<..._k16_..._deals.csv> \
        --first-k 16 --second-k 4
Every deals file must sit in the same results folder; the comparison is written there as
paired_k<first>_minus_k<second>_dev_n<shared deals>.csv (one row: first_k, second_k,
shared_deals, mean, ci_low, ci_high) and .json (the input files and the git state).
"""

import argparse
import csv
import json
import random
from pathlib import Path

from evaluate_agents import git_state

from stacker.evaluate import bootstrap_ci


def paired_difference_on_shared_deals(deals_files, first_k, second_k):
    """
    The per-deal gap between two k on the deals both played, with its mean and 95% CI.
    deals_files: paths of _deals.csv files (columns samples_per_move, deal_index, difference).
    first_k, second_k: the two k to compare; the gap is first minus second.
    Returns (shared_deals, mean, ci_low, ci_high); shared_deals is the sorted deal indices used.
    Raises ValueError if one (k, deal) appears twice across the files, a k is missing, or the two
    k share no deal.
    """
    # differences[k][deal_index] = that deal's paired difference at k, from every file.
    differences = {}
    for path in deals_files:
        with open(path) as file:
            for row in csv.DictReader(file):
                samples_per_move = int(row["samples_per_move"])
                deal_index = int(row["deal_index"])
                if samples_per_move not in differences:
                    differences[samples_per_move] = {}
                # The same (k, deal) in two files would be two runs of one deal; picking one
                # silently could hide which run the number came from.
                if deal_index in differences[samples_per_move]:
                    raise ValueError(f"k={samples_per_move} deal {deal_index} appears twice")
                differences[samples_per_move][deal_index] = float(row["difference"])

    for samples_per_move in (first_k, second_k):
        if samples_per_move not in differences:
            raise ValueError(f"no rows for k={samples_per_move} in the deals files")

    # Only deals both k played are compared, matched by deal_index.
    shared_deals = sorted(set(differences[first_k]) & set(differences[second_k]))
    if len(shared_deals) == 0:
        raise ValueError(f"k={first_k} and k={second_k} share no deal")

    deal_gaps = []
    for deal_index in shared_deals:
        deal_gaps.append(differences[first_k][deal_index] - differences[second_k][deal_index])

    # Seeded by the pair, so a rerun on the same files gives the same CI.
    mean, ci_low, ci_high = bootstrap_ci(deal_gaps, random.Random(f"paired:k{first_k}-k{second_k}"))
    return shared_deals, mean, ci_low, ci_high


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--deals-files", nargs="+", required=True, help="_deals.csv files, one results folder")
    parser.add_argument("--first-k", type=int, required=True, help="k whose gain is measured")
    parser.add_argument("--second-k", type=int, required=True, help="k it is measured against")
    args = parser.parse_args()

    # The comparison belongs with the evals it reads, so they must share one folder.
    folders = set()
    for path in args.deals_files:
        folders.add(Path(path).resolve().parent)
    if len(folders) != 1:
        raise ValueError("the deals files are in more than one results folder")
    out_dir = folders.pop()

    commit, uncommitted_changes = git_state()
    shared_deals, mean, ci_low, ci_high = paired_difference_on_shared_deals(
        args.deals_files, args.first_k, args.second_k
    )

    name = f"paired_k{args.first_k}_minus_k{args.second_k}_dev_n{len(shared_deals)}"
    with open(out_dir / (name + ".csv"), "w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(["first_k", "second_k", "shared_deals", "mean", "ci_low", "ci_high"])
        writer.writerow([args.first_k, args.second_k, len(shared_deals), mean, ci_low, ci_high])

    input_names = []
    for path in args.deals_files:
        input_names.append(Path(path).name)
    summary = {
        "first_k": args.first_k,
        "second_k": args.second_k,
        "deals_files": input_names,
        "first_shared_deal": shared_deals[0],
        "last_shared_deal": shared_deals[-1],
        "git_commit": commit,
        "uncommitted_changes": uncommitted_changes,
    }
    with open(out_dir / (name + ".json"), "w") as file:
        json.dump(summary, file, indent=2)

    print(
        f"k{args.first_k} - k{args.second_k}: mean {mean:+.4f}, 95% CI [{ci_low:+.4f}, "
        f"{ci_high:+.4f}] on {len(shared_deals)} shared deals"
    )


if __name__ == "__main__":
    main()
