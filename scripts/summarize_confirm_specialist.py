"""
M4 `specialist` confirm summary (decision log 2026-12-03 pre-registration, 2026-12-04
clarification). Reads the sealed-deal _deals.csv files evaluate_checkpoints.py --confirm wrote
under results/specialist/runs/, and writes one JSON object to results/specialist/confirm_summary.json:
- ladder: W1024 per seed vs random, greedy, heuristic; a rung passes if every seed's CI low > 0.
- rung4: per seed, per-deal (heuristic BR edge - specialist BR edge); passes if every CI low > 0.
- width: W1024 - W512 per field, two-level bootstrap (stacker.arms.paired_seed_gaps).
Every bootstrap draws from one Random(INTERVAL_SEED) in a fixed order, so a rerun is byte-identical.

Run from the repo root:  PYTHONPATH=src .venv/bin/python scripts/summarize_confirm_specialist.py
"""

import json
import random
import statistics
from pathlib import Path

from stacker.arms import end_scores, paired_seed_gaps, same_deals_scores
from stacker.evaluate import bootstrap_ci

RESULTS = Path("results/specialist/runs")
SUMMARY_PATH = Path("results/specialist/confirm_summary.json")
PREFIX = "4p1d_dmc_teapot_a24"
SEEDS = (0, 1, 2)
FINAL_UPDATES = 93750
BR_FINAL_UPDATES = 6250
DEALS = 1000
INTERVAL_SEED = 0
LADDER_FIELDS = ("random", "greedy", "heuristic")
WIDTH_FIELDS = ("heuristic", "mixed-styles", "mixed-nets", "greedy")
# Pre-registered BR seeds: confirm seed s is attacked by BR seed 30 + s (30, 31, 32).
BR_SEED_OFFSET = 30
STYLES_SUFFIX = f"_vs_{PREFIX}_u18750_seed20_ckpt18750"


def deals_csv(run, seed, suffix):
    """Path of one run's sealed-deal _deals.csv; suffix names a mixed table or net field."""
    name = f"{run}_eval_sealed_n{DEALS}_seed{seed}{suffix}_deals.csv"
    return RESULTS / run / name


def field_file_suffix(field):
    """The file-name suffix evaluate_checkpoints gives each field's result."""
    if field == "mixed-styles":
        return "_mixed-styles" + STYLES_SUFFIX
    elif field == "mixed-nets":
        return "_mixed-nets"
    else:
        return ""


def net_scores(width, seed, field):
    """(deal_indices, scores) of the seed's W1024 or W512 confirm net on one field."""
    run = f"{PREFIX}_u{FINAL_UPDATES}_seed{seed}_w{width}"
    path = deals_csv(run, seed, field_file_suffix(field))
    return end_scores(path, field, [FINAL_UPDATES])


def interval_row(values, rng):
    """Mean, 95% bootstrap CI over deals, and whether the CI low clears 0."""
    mean, low, high = bootstrap_ci(values, rng)
    return {"mean": mean, "ci_low": low, "ci_high": high, "passed": low > 0}


def main():
    rng = random.Random(INTERVAL_SEED)
    output = {"ladder": {}, "rung4": {}, "width": {}, "w512": {}}

    # Ladder: W1024 alone against each scripted field, every seed.
    for field in LADDER_FIELDS:
        seed_rows = []
        for seed in SEEDS:
            _, scores = net_scores(1024, seed, field)
            row = interval_row(scores, rng)
            row["seed"] = seed
            seed_rows.append(row)
        seed_means = []
        all_passed = True
        for row in seed_rows:
            seed_means.append(row["mean"])
            if not row["passed"]:
                all_passed = False
        output["ladder"][field] = {
            "seeds": seed_rows,
            "mean_of_seeds": statistics.mean(seed_means),
            "sd_of_seeds": statistics.stdev(seed_means),
            "passed": all_passed,
        }

    # Rung 4: per deal, the heuristic BR's edge minus the specialist BR's edge, same deals.
    rung4_rows = []
    rung4_passed = True
    for seed in SEEDS:
        br_seed = BR_SEED_OFFSET + seed
        specialist_run = f"{PREFIX}_u{BR_FINAL_UPDATES}_seed{br_seed}_br-specialist_of-seed{seed}-w1024"
        heuristic_run = f"{PREFIX}_u{BR_FINAL_UPDATES}_seed{br_seed}_br-heuristic_of-seed{seed}-w1024"
        net_suffix = f"_vs_{PREFIX}_u{FINAL_UPDATES}_seed{seed}_w1024_ckpt{FINAL_UPDATES}"
        specialist = end_scores(deals_csv(specialist_run, seed, net_suffix), "net",
                                [BR_FINAL_UPDATES])
        heuristic = end_scores(deals_csv(heuristic_run, seed, ""), "heuristic",
                               [BR_FINAL_UPDATES])
        heuristic_scores, paired = same_deals_scores(heuristic, [specialist])
        specialist_scores = paired[0]
        differences = []
        for deal_index in range(len(heuristic_scores)):
            differences.append(heuristic_scores[deal_index] - specialist_scores[deal_index])
        row = interval_row(differences, rng)
        row["seed"] = seed
        row["heuristic_br"] = interval_row(heuristic_scores, rng)
        row["specialist_br"] = interval_row(specialist_scores, rng)
        if not row["passed"]:
            rung4_passed = False
        rung4_rows.append(row)
    output["rung4"] = {"seeds": rung4_rows, "passed": rung4_passed}

    # Width: W1024 - W512, each seed paired with its own, two-level bootstrap over seeds and deals.
    for field in WIDTH_FIELDS:
        wide = {}
        narrow = {}
        for seed in SEEDS:
            wide[seed] = net_scores(1024, seed, field)
            narrow[seed] = net_scores(512, seed, field)
        seed_rows, mean, low, high, _ = paired_seed_gaps(wide, narrow, rng)
        # Pre-registered width rule: a loss is a CI upper bound < 0.
        output["width"][field] = {
            "seeds": seed_rows, "mean": mean, "ci_low": low, "ci_high": high,
            "loss": high < 0,
        }
        # Each width's own score on the field, per seed, for the table beside the gap.
        own_rows = []
        for seed in SEEDS:
            own = {"seed": seed}
            own["w1024"] = interval_row(wide[seed][1], rng)
            own["w512"] = interval_row(narrow[seed][1], rng)
            own_rows.append(own)
        output["w512"][field] = own_rows

    # Same layout print() gave the first time: indent 1, trailing newline.
    SUMMARY_PATH.write_text(json.dumps(output, indent=1) + "\n")
    print(f"wrote: {SUMMARY_PATH}")


if __name__ == "__main__":
    main()
