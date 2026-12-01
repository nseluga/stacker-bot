"""
The width rule on the real runs (decision log 2026-11-26; Nate, 2026-12-01): W1024 Adam 3e-4
against the same config at width 512, each seed paired with the same seed of the 512 base, on
1,000 dev deals (seed 22), end checkpoints 35,000 / 36,250 / 37,500.

Mechanism: stacker.arms.paired_seed_gaps, once per field (heuristic, greedy, and each mixed
table every run has played). Each field gets its own pass flag; none is the deciding field.
Nate weighs the fields together (2026-12-01: every table matters, some more than others).

Input: results/specialist_explore/arms_adam.json: its control seeds are the 512 base, its
"width" family's runs (run, second_seed_run, more_seed_runs) the 1024 seeds.
Writes results/specialist_explore/width_paired.csv: per field, one row per seed (gap and its
interval over deals) and one "all" row (mean gap, seed-level interval, passed).

Run from the repo root:
    PYTHONPATH=src .venv/bin/python scripts/width_paired.py
"""

import csv
import json
import random

from plot_arms import (EVAL_SEED, FIELDS, MIXED_TABLES, RESULTS_DIR, read_curve,
                       run_field_scores, run_mixed_path, seed_of, seed_runs)
from stacker.arms import paired_seed_gaps

ARMS_JSON = RESULTS_DIR / "arms_adam.json"
OUTPUT_CSV = RESULTS_DIR / "width_paired.csv"
WIDTH_FAMILY = "width"


def scores_by_seed(runs, curves, field, arm_length):
    """
    {seed: (deal_indices, scores) on field} for the given runs, or None when any run lacks
    that mixed table (the field is then left out).
    """
    by_seed = {}
    for run in runs:
        if field in MIXED_TABLES:
            path = run_mixed_path(RESULTS_DIR, curves[run], run, field, arm_length)
            if not path.exists():
                return None
        by_seed[seed_of(run)] = run_field_scores(RESULTS_DIR, curves[run], run, field,
                                                 arm_length)
    return by_seed


def main():
    """Runs the paired width rule on every field and writes OUTPUT_CSV."""
    arms = json.loads(ARMS_JSON.read_text())
    arm_length = arms["arm_length_updates"]
    base_runs = arms["control"]
    arm_runs = seed_runs(arms["families"][WIDTH_FAMILY][0])

    curves = {}
    for run in base_runs + arm_runs:
        curves[run] = read_curve(RESULTS_DIR, run)

    rows = []
    for field in list(FIELDS) + list(MIXED_TABLES):
        base_by_seed = scores_by_seed(base_runs, curves, field, arm_length)
        arm_by_seed = scores_by_seed(arm_runs, curves, field, arm_length)
        if base_by_seed is None or arm_by_seed is None:
            print(f"{field}: not every run played it, left out")
            continue
        # A named rng per field so the intervals replay.
        rng = random.Random(f"{EVAL_SEED}:width-paired:{field}")
        seed_rows, mean, ci_low, ci_high, passed = paired_seed_gaps(arm_by_seed, base_by_seed,
                                                                    rng)
        for seed_row in seed_rows:
            rows.append({"field": field, "seed": seed_row["seed"], "gap": seed_row["gap"],
                         "ci_low": seed_row["ci_low"], "ci_high": seed_row["ci_high"],
                         "passed": ""})
        rows.append({"field": field, "seed": "all", "gap": mean, "ci_low": ci_low,
                     "ci_high": ci_high, "passed": passed})

    with open(OUTPUT_CSV, "w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(f"{row['field']:13} {row['seed']:>4} {row['gap']:+.3f} "
              f"[{row['ci_low']:+.3f}, {row['ci_high']:+.3f}] {row['passed']}")
    print(f"wrote {OUTPUT_CSV}")


if __name__ == "__main__":
    main()
