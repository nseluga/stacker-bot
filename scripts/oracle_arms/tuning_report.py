"""
Reads the MCMC sampler tuning ladder (decision log 2026-12-14, "Pre-registered: sampler tuning
before building the search").

Each input is one run_weighted_guess.py run at the same deals, seed, stride and --max-unseen, with
one step count S per run (100, 200, 400, ...). For each search cutoff (15, 20, 25 unseen cards)
the report keeps the decisions at or below the cutoff and reads:
  - p_eq with its 95% deal-bootstrap CI (keep_true_scale), the accuracy on the keep_true ruler;
  - the median feasible endpoints: of the 16 chains, how many end on a deal that explains every
    past rival move (the run's ess);
  - between each run and the next (S then 2S), the paired change in p_eq. Pairing means both runs
    are resampled with the same picked deals, so deal-to-deal luck cancels and only the sampler's
    change is left. A CI that contains 0 means more steps no longer moves the reading: settled.
The pre-registered bars are p_eq CI low >= 0.5 and median feasible endpoints >= 8 of 16.

Run: PYTHONPATH=src:scripts .venv/bin/python scripts/oracle_arms/tuning_report.py RUN.npz [RUN.npz ...]
Output: results/specialist_analysis/weighted_guess/tuning_<first run's name>.{csv,json,png}
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from owner_probe.keep_true_scale import keep_true_with_ci, resampled_keep_true
from stacker.oracle import NOT_UNSEEN
from stacker.style_profiles import CI_HIGH_PERCENT, CI_LOW_PERCENT, draw_deals

from oracle_arms.run_cheating_search import BOOTSTRAP_SEED
from oracle_arms.run_weighted_guess import OUTPUT_DIR

# The search cutoffs read, in unseen cards (decision log 2026-12-14).
CUTOFFS = [15, 20, 25]
# Bars: the keep_true at which late search paid, and half of the 16 chains feasible.
MIN_P_EQ_LOW = 0.5
MIN_MEDIAN_FEASIBLE = 8.0
FIGURE_SIZE = (6, 4)
FIGURE_DPI = 150
SERIES_COLORS = ["tab:green", "tab:orange", "tab:purple"]


def load_run(npz_path):
    """
    One run of run_weighted_guess.py: its row arrays (ROW_FIELDS) plus its step count S, read from
    the json beside the npz. Returns dict field -> array, and "steps" -> int.
    """
    npz_path = Path(npz_path)
    run = dict(np.load(npz_path))
    with open(npz_path.with_suffix(".json")) as handle:
        run["steps"] = json.load(handle)["steps"]
    return run


def rows_at_or_below(run, cutoff):
    """
    Which rows a search with this cutoff would search at: the deciding seat has at most `cutoff`
    unseen cards. run["labels"] int [T, C]: each card's owner, NOT_UNSEEN for cards the seat sees.
    Returns bool [T].
    """
    unseen_counts = np.sum(run["labels"] != NOT_UNSEEN, axis=1)
    return unseen_counts <= cutoff


def rows_in_key_order(run, keep):
    """
    The kept rows' indices sorted by (deal, decision), so two runs over the same decisions line
    up row for row whatever order their workers wrote them in. keep bool [T]. Returns int [T_kept].
    """
    kept_indices = np.flatnonzero(keep)
    order = np.lexsort((run["decision"][kept_indices], run["deal"][kept_indices]))
    return kept_indices[order]


def cutoff_reading(run, cutoff, times_picked):
    """
    p_eq with CI and median feasible endpoints over the rows at or below one cutoff.
    times_picked int [R, D]: draw_deals over the D deals that have such rows.
    Returns dict with keep_true_with_ci's fields, decisions, and median_feasible.
    """
    rows = rows_in_key_order(run, rows_at_or_below(run, cutoff))
    unseen = (run["labels"][rows] != NOT_UNSEEN).astype(np.float64)
    reading = keep_true_with_ci(run["card_losses"][rows], run["floor_losses"][rows], unseen,
                                run["deal"][rows], times_picked)
    reading["decisions"] = int(len(rows))
    reading["median_feasible"] = float(np.median(run["ess"][rows]))
    return reading


def paired_step_difference(earlier, later, cutoff, times_picked):
    """
    p_eq(later) - p_eq(earlier) over the rows at or below one cutoff, with a 95% CI from resampling
    whole deals, the same picks for both runs. earlier, later: load_run dicts over the same
    (deal, decision) rows. times_picked int [R, D] as cutoff_reading.
    Returns dict: difference, difference_low, difference_high.
    """
    earlier_rows = rows_in_key_order(earlier, rows_at_or_below(earlier, cutoff))
    later_rows = rows_in_key_order(later, rows_at_or_below(later, cutoff))
    # Self-check: the two runs read the same decisions, else the difference is not paired.
    assert np.array_equal(earlier["deal"][earlier_rows], later["deal"][later_rows])
    assert np.array_equal(earlier["decision"][earlier_rows], later["decision"][later_rows])

    resampled = []
    for run, rows in [(earlier, earlier_rows), (later, later_rows)]:
        unseen = (run["labels"][rows] != NOT_UNSEEN).astype(np.float64)
        resampled.append(resampled_keep_true(run["card_losses"][rows], run["floor_losses"][rows], unseen,
                                             run["deal"][rows], times_picked))
    resampled_difference = resampled[1] - resampled[0]
    difference_low, difference_high = np.percentile(resampled_difference, [CI_LOW_PERCENT, CI_HIGH_PERCENT])

    # The point estimate is the difference on the full data, as keep_true_with_ci reads p_eq.
    earlier_reading = cutoff_reading(earlier, cutoff, times_picked)
    later_reading = cutoff_reading(later, cutoff, times_picked)
    return {
        "difference": later_reading["p_equivalent"] - earlier_reading["p_equivalent"],
        "difference_low": float(difference_low),
        "difference_high": float(difference_high),
    }


def tuning_report(runs):
    """
    One table row per (run, cutoff): the reading, the bars, and the paired change from the run
    before (blank for the first). runs: load_run dicts sorted by steps.
    Returns list of dicts.
    """
    report = []
    for cutoff in CUTOFFS:
        # One bootstrap draw per cutoff, shared by every run, so all changes are paired.
        deal_count = len(np.unique(runs[0]["deal"][rows_at_or_below(runs[0], cutoff)]))
        times_picked = draw_deals(deal_count, np.random.default_rng(BOOTSTRAP_SEED))
        for run_index in range(len(runs)):
            run = runs[run_index]
            reading = cutoff_reading(run, cutoff, times_picked)
            row = {"cutoff": cutoff, "steps": run["steps"]}
            row.update(reading)
            row["clears_p_eq_bar"] = reading["p_equivalent_low"] >= MIN_P_EQ_LOW
            row["clears_feasible_bar"] = reading["median_feasible"] >= MIN_MEDIAN_FEASIBLE
            if run_index == 0:
                row["difference"] = None
                row["difference_low"] = None
                row["difference_high"] = None
                row["settled"] = None
            else:
                change = paired_step_difference(runs[run_index - 1], run, cutoff, times_picked)
                row.update(change)
                row["settled"] = change["difference_low"] <= 0.0 <= change["difference_high"]
            report.append(row)
    return report


def plot_report(report, png_path):
    """p_eq against S, one line with CI bars per cutoff, and the 0.5 bar dashed."""
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    for cutoff_index in range(len(CUTOFFS)):
        cutoff = CUTOFFS[cutoff_index]
        steps = []
        p_values = []
        below = []
        above = []
        for row in report:
            if row["cutoff"] == cutoff:
                steps.append(row["steps"])
                p_values.append(row["p_equivalent"])
                below.append(row["p_equivalent"] - row["p_equivalent_low"])
                above.append(row["p_equivalent_high"] - row["p_equivalent"])
        axis.errorbar(steps, p_values, yerr=[below, above], marker="o", capsize=4,
                      color=SERIES_COLORS[cutoff_index], label=f"≤ {cutoff} unseen cards")
    axis.axhline(MIN_P_EQ_LOW, color="grey", linestyle="--", linewidth=0.8, label="bar: CI low ≥ 0.5")
    axis.set_xscale("log", base=2)
    axis.set_xlabel("MCMC steps per chain (S)")
    axis.set_ylabel("p_eq (keep_true scale)")
    axis.set_title("Sampler tuning, 16 chains, dev seed 40")
    axis.legend(loc="lower right", fontsize="small")
    figure.tight_layout()
    figure.savefig(png_path, dpi=FIGURE_DPI)
    plt.close(figure)


def main():
    """Loads the ladder's runs, writes the report as csv, json and a plot."""
    parser = argparse.ArgumentParser(description="MCMC tuning ladder report.")
    parser.add_argument("runs", nargs="+", help="run_weighted_guess .npz files, one per step count")
    args = parser.parse_args()

    runs = []
    for path in args.runs:
        runs.append(load_run(path))
    runs.sort(key=lambda run: run["steps"])
    report = tuning_report(runs)

    stem = "tuning_" + Path(args.runs[0]).stem
    with open(OUTPUT_DIR / f"{stem}.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(report[0].keys()))
        writer.writeheader()
        for row in report:
            writer.writerow(row)
    with open(OUTPUT_DIR / f"{stem}.json", "w") as handle:
        json.dump({"runs": args.runs, "report": report}, handle, indent=2)
    plot_report(report, OUTPUT_DIR / f"{stem}.png")
    for row in report:
        print(f"cutoff {row['cutoff']} S {row['steps']}: p_eq {row['p_equivalent']:.3f} "
              f"[{row['p_equivalent_low']:.3f}, {row['p_equivalent_high']:.3f}], "
              f"median feasible {row['median_feasible']:.1f}, change {row['difference']}, settled {row['settled']}")


if __name__ == "__main__":
    main()
