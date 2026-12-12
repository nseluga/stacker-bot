"""
Plots the honest search keep_true curve (stage plan `specialist_levers`, stage 2c piece 9).

Each point is one run of run_cheating_search.py: the search player's points per hand minus the
greedy specialist's, against the same noisy field, with its 95% deal-bootstrap interval. The
x axis is keep_true, the chance that a guessed deal keeps each unseen card with its true owner:
0 is a fair guess from the seat's own view, 1 is the cheating search (its own earlier run). The
curve shows how good a guess about the rival hands must be before search beats the specialist.
The dashed line is the +0.05 reading rule, which is read at keep_true 0 only.

Run: PYTHONPATH=src:scripts .venv/bin/python scripts/oracle_arms/plot_honest_curve.py
Output: results/specialist_explore/oracle_cheating_search/honest_curve_k16_field-eps0.25.{csv,png}
"""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

REPO_ROOT = Path(__file__).resolve().parents[2]
RESULTS_DIR = REPO_ROOT / "results" / "specialist_explore" / "oracle_cheating_search"
# The curve's run settings: guesses per turn and the field's off-top move rate.
SAMPLES = 16
FIELD_EPSILON = 0.25
# The cheating search's run on the same field is the keep_true 1 point.
CHEATING_KEEP_TRUE = 1.0
# The +0.05 points-per-hand reading rule (decision log 2026-12-11).
READING_THRESHOLD = 0.05
FIGURE_SIZE = (6, 4)
FIGURE_DPI = 150


def curve_rows():
    """
    One row per point of the curve, sorted by keep_true: keep_true, gap, gap_low, gap_high,
    deals, override_rate and the agent that played it. Honest points come from their summary
    files; the cheating search's summary on the same field is the keep_true 1 point.
    """
    rows = []
    pattern = f"summary_honest-k{SAMPLES}-p*_field-eps{FIELD_EPSILON:.2f}.json"
    for path in sorted(RESULTS_DIR.glob(pattern)):
        summary = json.loads(path.read_text())
        rows.append(curve_row(summary["keep_true"], summary, "honest"))

    cheating_path = RESULTS_DIR / f"summary_field-eps{FIELD_EPSILON:.2f}.json"
    cheating_summary = json.loads(cheating_path.read_text())
    rows.append(curve_row(CHEATING_KEEP_TRUE, cheating_summary, "cheating"))

    rows.sort(key=row_keep_true)
    return rows


def curve_row(keep_true, summary, agent):
    """One curve point from a run summary."""
    return {
        "keep_true": keep_true, "gap": summary["gap"], "gap_low": summary["gap_low"],
        "gap_high": summary["gap_high"], "deals": summary["deals"],
        "override_rate": summary["override_rate"], "agent": agent,
    }


def row_keep_true(row):
    return row["keep_true"]


def write_curve(rows):
    """Writes the curve as a CSV and a PNG beside the run summaries; returns the PNG path."""
    stem = f"honest_curve_k{SAMPLES}_field-eps{FIELD_EPSILON:.2f}"
    with open(RESULTS_DIR / f"{stem}.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row)

    # Error bars are drawn as distances below and above each gap.
    keep_trues = []
    gaps = []
    below = []
    above = []
    for row in rows:
        keep_trues.append(row["keep_true"])
        gaps.append(row["gap"])
        below.append(row["gap"] - row["gap_low"])
        above.append(row["gap_high"] - row["gap"])

    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    axis.errorbar(keep_trues, gaps, yerr=[below, above], marker="o", capsize=4, color="tab:blue")
    axis.axhline(0, color="black", linewidth=0.8)
    axis.axhline(READING_THRESHOLD, color="grey", linestyle="--", linewidth=0.8, label="+0.05 rule (read at 0)")
    axis.set_xlabel("keep_true: chance a guess keeps each unseen card with its owner")
    axis.set_ylabel("search − specialist, points per hand")
    axis.set_title(f"Honest search, top 3 moves, k = {SAMPLES}, field ε = {FIELD_EPSILON}")
    axis.legend(loc="upper left")
    figure.tight_layout()
    png_path = RESULTS_DIR / f"{stem}.png"
    figure.savefig(png_path, dpi=FIGURE_DPI)
    plt.close(figure)
    return png_path


def main():
    rows = curve_rows()
    for row in rows:
        print(f"keep_true {row['keep_true']:.2f}: {row['gap']:+.3f} [{row['gap_low']:+.3f}, {row['gap_high']:+.3f}]")
    print(f"figure: {write_curve(rows)}")


if __name__ == "__main__":
    main()
