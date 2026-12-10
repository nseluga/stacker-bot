"""
Report of the owner probe (stage plan `specialist_levers`, stage 2b).

Runs every reading on the collected rows: the floor (card counts only), a linear probe on the
raw inputs (state and history, what the net reads), and a linear probe on z and on each hidden
layer of the MLP. Each reading is scored on the same held-out deals. Uncertainty comes from
resampling whole test deals; every reading is resampled with the same draw, so each reading's
gap to the floor is a paired difference measured on the very same cards.

No cutoffs: the numbers and the plot are read and judged (stage plan, revised 2026-12-09).
Run: PYTHONPATH=src .venv/bin/python scripts/owner_probe/report.py --rows <rows .npz>
Output: results/specialist_analysis/owner_probe/{summary.json, by_input.csv, probe_by_input.png}
"""

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# The script lives in scripts/owner_probe/; its siblings in scripts/ are imported by name.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from evaluate_agents import git_state
from owner_probe.fit import fit_owner_probe, floor_log_loss

from stacker.style_profiles import CI_HIGH_PERCENT, CI_LOW_PERCENT, draw_deals

REPO_ROOT = Path(__file__).resolve().parents[2]
OUTPUT_DIR = REPO_ROOT / "results" / "specialist_analysis" / "owner_probe"
FLOOR = "floor"
RAW = "raw"
HISTORY_SUMMARY = "z"
# Hidden layers are named h1 (first) to hL (last, just before the output layer).
HIDDEN_PREFIX = "h"
# Fixed seed for the bootstrap draw, so the CIs rebuild exactly.
BOOTSTRAP_SEED = 22
# The per-row numbers every reading returns, in this order.
SCORE_FIELDS = ("loss_sums", "correct_counts", "card_counts")


def ratio_with_ci(numerators, denominators, times_picked):
    """
    A pooled ratio sum(numerators) / sum(denominators) and its 95% CI over resampled deals.
    numerators, denominators: float [D], one total per deal. times_picked: int [R, D] from
    draw_deals, how often each deal is in each resample.
    Returns (point, low, high, resampled float [R]).
    """
    point = numerators.sum() / denominators.sum()
    resampled = (times_picked @ numerators) / (times_picked @ denominators)
    low, high = np.percentile(resampled, [CI_LOW_PERCENT, CI_HIGH_PERCENT])
    return point, low, high, resampled


def deal_bootstrap(scores_by_reading, row_deals):
    """
    Mean log-loss and accuracy per reading with 95% CIs from resampling whole deals, plus each
    reading's paired gap to the floor.
    scores_by_reading: dict reading name -> (loss_sums, correct_counts, card_counts), each
      float [T] over the same T test rows in the same order; must include FLOOR.
    row_deals: int [T], the deal of each test row.
    Returns dict reading name -> dict with log_loss, accuracy and gap_to_floor (log-loss minus
    the floor's; negative = the reading knows more than the card counts), each as a value and
    its _low and _high CI bounds.
    """
    # Totals per deal: a resample then picks whole deals, and the pooled ratio over the picked
    # deals is sum(picked totals) / sum(picked cards), each card weighted equally.
    deal_ids, deal_of_row = np.unique(row_deals, return_inverse=True)
    num_deals = len(deal_ids)

    # One draw shared by every reading: resample r holds the same deals for all of them.
    times_picked = draw_deals(num_deals, np.random.default_rng(BOOTSTRAP_SEED))

    loss_point = {}
    loss_resampled = {}
    stats = {}
    for name in scores_by_reading:
        loss_sums, correct_counts, card_counts = scores_by_reading[name]
        deal_loss = np.bincount(deal_of_row, weights=loss_sums, minlength=num_deals)
        deal_correct = np.bincount(deal_of_row, weights=correct_counts, minlength=num_deals)
        deal_cards = np.bincount(deal_of_row, weights=card_counts, minlength=num_deals)

        point, low, high, resampled = ratio_with_ci(deal_loss, deal_cards, times_picked)
        loss_point[name] = point
        loss_resampled[name] = resampled
        accuracy, accuracy_low, accuracy_high, unused = ratio_with_ci(deal_correct, deal_cards, times_picked)
        stats[name] = {
            "log_loss": point, "log_loss_low": low, "log_loss_high": high,
            "accuracy": accuracy, "accuracy_low": accuracy_low, "accuracy_high": accuracy_high,
        }

    # The gap per resample is a difference on the same deals, so shared deal noise cancels.
    for name in scores_by_reading:
        gaps = loss_resampled[name] - loss_resampled[FLOOR]
        gap_low, gap_high = np.percentile(gaps, [CI_LOW_PERCENT, CI_HIGH_PERCENT])
        stats[name]["gap_to_floor"] = loss_point[name] - loss_point[FLOOR]
        stats[name]["gap_to_floor_low"] = gap_low
        stats[name]["gap_to_floor_high"] = gap_high
    return stats


def reading_inputs(rows):
    """
    The input each probe reads, in plot order: raw, z, then h1 to hL.
    rows: the collected .npz (as np.load gives it). Returns a list of (name, features [N, F]).
    """
    # Raw inputs: the state and the flattened history side by side, what the net itself reads.
    raw = np.concatenate([rows["state"], rows["history"]], axis=1)
    inputs = [(RAW, raw), (HISTORY_SUMMARY, rows["history_summary"])]
    hidden_layers = rows["hidden_layers"]  # [N, L, width]
    for layer in range(hidden_layers.shape[1]):
        inputs.append((f"{HIDDEN_PREFIX}{layer + 1}", hidden_layers[:, layer, :]))
    return inputs


def probe_summary(rows):
    """
    Runs every reading on the collected rows and bootstraps their test scores.
    rows: the collected .npz. Returns a record dict: readings (names in plot order), stats
    (deal_bootstrap's output), fits (per probe: weight_decay, epochs, validation_loss, seconds),
    and the row, deal and test counts.
    """
    labels = rows["labels"]
    cards_left = rows["cards_left"]
    deals = rows["deal"]

    readings = [FLOOR]
    scores_by_reading = {}
    fits = {}
    test_rows = None
    for name, features in reading_inputs(rows):
        start = time.perf_counter()
        result = fit_owner_probe(features, labels, cards_left, deals)
        seconds = time.perf_counter() - start

        # The split is seeded, so every probe is scored on the same test rows; the paired
        # bootstrap relies on it.
        if test_rows is None:
            test_rows = result["test_rows"]
        assert np.array_equal(result["test_rows"], test_rows)

        readings.append(name)
        scores_by_reading[name] = (result["loss_sums"], result["correct_counts"], result["card_counts"])
        fits[name] = {
            "rank": result["rank"],
            "weight_decay": result["weight_decay"],
            "epochs": result["epochs"],
            "validation_loss": result["validation_loss"],
            "seconds": seconds,
        }
        print(f"{name}: test log-loss {result['loss_sums'].sum() / result['card_counts'].sum():.4f}, "
              f"rank {result['rank']}, weight decay {result['weight_decay']}, epochs {result['epochs']}, {seconds:.0f}s")

    # The floor needs no fit; it is scored on the same test rows.
    scores_by_reading[FLOOR] = floor_log_loss(cards_left[test_rows], labels[test_rows])

    return {
        "readings": readings,
        "stats": deal_bootstrap(scores_by_reading, deals[test_rows]),
        "fits": fits,
        "rows": int(len(deals)),
        "deals": int(len(np.unique(deals))),
        "test_rows": int(len(test_rows)),
        "test_deals": int(len(np.unique(deals[test_rows]))),
    }


def write_report(record, rows_path, output_dir):
    """
    Writes summary.json (record plus the rows file and git state), by_input.csv (one line per
    reading) and probe_by_input.png (test log-loss and gap to the floor per reading, with CIs)
    into output_dir.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    commit, uncommitted_code = git_state(REPO_ROOT)
    record = dict(record)
    record["rows_file"] = rows_path.name
    record["git_commit"] = commit
    record["uncommitted_code"] = uncommitted_code
    (output_dir / "summary.json").write_text(json.dumps(record, indent=2) + "\n")

    readings = record["readings"]
    stats = record["stats"]
    columns = ["log_loss", "log_loss_low", "log_loss_high", "accuracy", "accuracy_low", "accuracy_high",
               "gap_to_floor", "gap_to_floor_low", "gap_to_floor_high"]
    with open(output_dir / "by_input.csv", "w", newline="") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["reading"] + columns + ["rank", "weight_decay", "epochs"])
        for name in readings:
            line = [name]
            for column in columns:
                line.append(f"{stats[name][column]:.5f}")
            # The floor has no fit, so its fit columns are blank.
            if name in record["fits"]:
                line.append(record["fits"][name]["rank"])
                line.append(record["fits"][name]["weight_decay"])
                line.append(record["fits"][name]["epochs"])
            else:
                line.append("")
                line.append("")
                line.append("")
            writer.writerow(line)

    # Error bars run from the CI's low end to its high end around each point.
    positions = np.arange(len(readings))
    panels = [
        ("log_loss", "log-loss per unseen card", "test log-loss (lower = knows more)"),
        ("gap_to_floor", "log-loss minus floor", "paired gap to the floor (below 0 = beyond card counts)"),
    ]
    figure, axes = plt.subplots(1, len(panels), figsize=(12, 4.5))
    for axis, (field, label, title) in zip(axes, panels):
        points = []
        below = []
        above = []
        for name in readings:
            points.append(stats[name][field])
            below.append(stats[name][field] - stats[name][field + "_low"])
            above.append(stats[name][field + "_high"] - stats[name][field])
        axis.errorbar(positions, points, yerr=[below, above], fmt="o", capsize=4)
        if field == "log_loss":
            axis.axhline(stats[FLOOR]["log_loss"], linestyle="--", color="gray", label="floor")
            axis.legend()
        else:
            axis.axhline(0.0, linestyle="--", color="gray")
        axis.set_xticks(positions)
        axis.set_xticklabels(readings)
        axis.set_xlabel("probe input")
        axis.set_ylabel(label)
        axis.set_title(title)
    figure.suptitle(f"owner probe on {record['test_deals']} held-out deals "
                    f"({record['test_rows']} decisions), 95% deal-bootstrap CIs")
    figure.tight_layout()
    figure.savefig(output_dir / "probe_by_input.png", dpi=150)
    plt.close(figure)


def main(argv=None):
    """Parses the command line, runs probe_summary on a rows file, writes the report."""
    parser = argparse.ArgumentParser(description="Owner probe report from collected rows.")
    parser.add_argument("--rows", type=Path, required=True, help="rows .npz from collect.py")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR, help="where the report goes")
    args = parser.parse_args(argv)

    rows = np.load(args.rows)
    record = probe_summary(rows)
    write_report(record, args.rows, args.output_dir)
    print(f"wrote: {args.output_dir}")


if __name__ == "__main__":
    main()
