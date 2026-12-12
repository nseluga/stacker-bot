"""
Places the owner probe on the honest-search keep_true curve (stage plan `specialist_levers`,
stage 2c follow-up; decision log 2026-12-11, "honest search needs a hand guess with keep_true
≳ 0.75").

The curve (scripts/oracle_arms/plot_honest_curve.py) says how good a guess about the rival hands
must be before honest search beats the specialist. This script says how good the guesses we can
make today are. It refits the owner probe on a few readings, converts each one's held-out score
to an equivalent keep_true p_eq with a deal-bootstrap CI (keep_true_scale.keep_true_with_ci), and
draws each reading as a dot on the curve at its p_eq. A second panel shows whether the best reading's stated
probabilities come true as stated: p_eq is only fair to a calibrated predictor.

Known limit: p_eq matches per-card accuracy; search uses whole guessed hands. A reading near
the bar is settled by the paired search eval itself, not by this plot.

Run: PYTHONPATH=src:scripts .venv/bin/python scripts/owner_probe/run_keep_true_scale.py
Output: results/specialist_analysis/owner_probe/keep_true_scale.{csv,json,png}
"""

import argparse
import csv
import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from evaluate_agents import git_state
from owner_probe.keep_true_scale import keep_true_summary
from owner_probe.report import FLOOR, HISTORY_SUMMARY, RAW, RAW_MLP, STATE

REPO_ROOT = Path(__file__).resolve().parents[2]
ROWS_FILE = REPO_ROOT / "runs" / "specialist_analysis" / "owner_probe_rows_dev_n2000_seed22.npz"
OUTPUT_DIR = REPO_ROOT / "results" / "specialist_analysis" / "owner_probe"
CURVE_FILE = (REPO_ROOT / "results" / "specialist_explore" / "oracle_cheating_search"
              / "honest_curve_k16_field-eps0.25.csv")
# The readings refit: the best raw inputs (linear and MLP), the state alone, and the net's z.
READINGS = (RAW, RAW_MLP, STATE, HISTORY_SUMMARY)
# Raw's held-out accuracy in summary.json (2026-12-10); the refit must reproduce it.
EXPECTED_RAW_ACCURACY = 0.4531
ACCURACY_TOLERANCE = 1e-3
OUTPUT_STEM = "keep_true_scale"
CSV_FIELDS = ("reading", "mean_true_probability", "chance_hit_rate", "p_equivalent",
              "p_equivalent_low", "p_equivalent_high", "accuracy")
FIGURE_SIZE = (11, 4.5)
FIGURE_DPI = 150
# The target zone starts at the first curve point whose CI clears zero (keep_true 0.75).
TARGET_KEEP_TRUE = 0.75
TARGET_ALPHA = 0.15
# Where the cluster's label sits, in data coordinates (keep_true, gap).
CLUSTER_LABEL_POSITION = (0.32, -0.08)
# Calibration bins with fewer guesses than this are left off the plot: their share is noise.
FEWEST_PLOTTED_GUESSES = 200


def read_curve():
    """The honest-search curve rows, as floats: keep_true, gap, gap_low, gap_high."""
    points = []
    with open(CURVE_FILE) as handle:
        for row in csv.DictReader(handle):
            points.append({
                "keep_true": float(row["keep_true"]), "gap": float(row["gap"]),
                "gap_low": float(row["gap_low"]), "gap_high": float(row["gap_high"]),
            })
    return points


def best_reading(summary):
    """The fitted reading (not the floor) with the highest p_eq."""
    best_name = None
    for name in summary:
        if name == FLOOR:
            continue
        if best_name is None or summary[name]["p_equivalent"] > summary[best_name]["p_equivalent"]:
            best_name = name
    return best_name


def write_outputs(summary, curve, rows_file):
    """Writes the CSV (one row per reading), the JSON (everything, with the git state) and the
    two-panel PNG; returns the PNG path."""
    with open(OUTPUT_DIR / f"{OUTPUT_STEM}.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(CSV_FIELDS))
        writer.writeheader()
        for name in summary:
            row = {"reading": name}
            for field in CSV_FIELDS[1:]:
                row[field] = summary[name][field]
            writer.writerow(row)

    commit, uncommitted_code = git_state(REPO_ROOT)
    record = {"readings": summary, "curve": curve, "rows_file": str(rows_file),
              "git_commit": commit, "uncommitted_code": uncommitted_code}
    (OUTPUT_DIR / f"{OUTPUT_STEM}.json").write_text(json.dumps(record, indent=2))

    figure, (curve_axis, calibration_axis) = plt.subplots(1, 2, figsize=FIGURE_SIZE)

    # Left: the curve with its CI bars, and each reading as a dot on it.
    keep_trues = []
    gaps = []
    below = []
    above = []
    for point in curve:
        keep_trues.append(point["keep_true"])
        gaps.append(point["gap"])
        below.append(point["gap"] - point["gap_low"])
        above.append(point["gap_high"] - point["gap"])
    curve_axis.errorbar(keep_trues, gaps, yerr=[below, above], marker="o", capsize=4,
                        color="black", label="honest search curve")
    curve_axis.axhline(0, color="black", linewidth=0.8)

    # The zone where the curve's CI clears zero: guesses this good let search beat the specialist.
    curve_axis.axvspan(TARGET_KEEP_TRUE, 1.0, color="tab:green", alpha=TARGET_ALPHA, label="search wins here")

    # Each reading as a dot on the curve: its p_eq on x, the curve's gap there (straight-line
    # between measured points) on y, so the dot's height is the search gain the reading predicts.
    probe_keep_trues = []
    probe_gaps = []
    for name in summary:
        if name == FLOOR:
            continue
        p_equivalent = summary[name]["p_equivalent"]
        probe_keep_trues.append(p_equivalent)
        probe_gaps.append(float(np.interp(p_equivalent, keep_trues, gaps)))
    curve_axis.scatter(probe_keep_trues, probe_gaps, color="tab:red", zorder=3, label="owner probe readings")

    # One label for the cluster: the readings sit too close together to label one by one.
    cluster_text = f"all probe readings:\nguess quality {min(probe_keep_trues):.3f}–{max(probe_keep_trues):.3f}"
    curve_axis.annotate(cluster_text, xy=(max(probe_keep_trues), max(probe_gaps)),
                        xytext=CLUSTER_LABEL_POSITION, textcoords="data", fontsize=9,
                        arrowprops={"arrowstyle": "->", "color": "tab:red"})
    curve_axis.set_xlabel("guess quality (0 = hand-size luck, 1 = perfect)")
    curve_axis.set_ylabel("search − specialist, points per hand")
    curve_axis.set_title("Where the owner probe sits on the honest-search curve")
    curve_axis.legend(loc="upper left", fontsize=8)

    # Right: the best reading's reliability; a calibrated predictor sits on the diagonal.
    best_name = best_reading(summary)
    stated = []
    came_true = []
    for row in summary[best_name]["calibration"]:
        if row["guesses"] >= FEWEST_PLOTTED_GUESSES:
            stated.append(row["mean_stated"])
            came_true.append(row["share_true"])
    calibration_axis.plot([0, 1], [0, 1], color="grey", linestyle="--", linewidth=0.8, label="calibrated")
    calibration_axis.plot(stated, came_true, marker="o", label=best_name)
    calibration_axis.set_xlabel("stated P(rival owns card), bin mean")
    calibration_axis.set_ylabel("share that came true")
    calibration_axis.set_title(f"Calibration, {best_name} (bins with ≥ {FEWEST_PLOTTED_GUESSES} guesses)")
    calibration_axis.legend(loc="upper left")

    figure.tight_layout()
    png_path = OUTPUT_DIR / f"{OUTPUT_STEM}.png"
    figure.savefig(png_path, dpi=FIGURE_DPI)
    plt.close(figure)
    return png_path


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    parser.add_argument("--rows", type=Path, default=ROWS_FILE, help="collected owner-probe rows (.npz)")
    args = parser.parse_args()

    rows = np.load(args.rows)
    summary = keep_true_summary(rows, READINGS)

    # Same split and grid as the 2026-12-10 report, so raw must land on its accuracy.
    raw_accuracy = summary[RAW]["accuracy"]
    print(f"raw accuracy {raw_accuracy:.4f} (expected {EXPECTED_RAW_ACCURACY})")
    assert abs(raw_accuracy - EXPECTED_RAW_ACCURACY) < ACCURACY_TOLERANCE

    best_name = best_reading(summary)
    print(f"best reading: {best_name}")
    for row in summary[best_name]["calibration"]:
        print(f"  stated {row['bin_low']:.1f}-{row['bin_high']:.1f}: {row['guesses']} guesses, "
              f"mean stated {row['mean_stated']:.3f}, share true {row['share_true']:.3f}")
    print(f"figure: {write_outputs(summary, read_curve(), args.rows)}")


if __name__ == "__main__":
    main()
